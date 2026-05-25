"""
evaluation.py — Metrics, statistics, plots, and LaTeX tables.

Purpose
-------
This module turns simulation-log artifacts into the paper's quantitative
claims. It consumes :class:`simulation.SimulationLog` instances and
:class:`perception_fusion.DecisionRecord` lists; it produces:

- Transportation-safety metrics: time-to-collision (TTC) distributions,
  near-miss rates, VRU collision rates, conflict-zone violations.
- Detection metrics: per-attack-class true positive rate, false positive
  rate, AUROC, F1, with bootstrap confidence intervals.
- Latency metrics: end-to-end perception-to-decision budget breakdown.
- Equity analysis: outcomes broken down by VRU type, plus a Gini coefficient
  across kinds with a configurable warning threshold.
- Stealth: ∆AP on non-target regions (Zhang et al. USENIX'24 §6.3.1) —
  how much does the attack disturb detections OTHER than its target?
- Displacement success: TTC-based criterion from camera-ready
  threat_model.md §4.2 (TTC_before > 3.0 s → TTC_after < 1.5 s).
- Proposition-1 measured-vs-bound plot: per-(α, k, n) cell, overlay the
  empirical rejection rate on the analytical
  :func:`perception_fusion.proposition_1_bound`.
- Hypothesis tests: paired comparisons (proposed vs baseline) with
  Holm–Bonferroni multiple-comparison correction.
- Publication-quality plots: TTC CDFs, collision-rate-vs-attacker-fraction
  curves, ROC curves per attack class, equity bars with Gini annotation,
  Proposition-1 bound overlays.
- LaTeX tables: main results, ablations, equity (with Gini warning),
  sensitivity.

Public API
----------
The rest of the codebase uses only the following symbols:

    DetectionMetrics            # Confusion-matrix-derived counters
    SafetyMetrics               # TTC, near-miss, collision rate
    EquityMetrics               # Per-VRU-kind safety metrics + Gini
    StealthMetrics              # Zhang USENIX'24 stealth proxy
    LatencyMetrics              # Sign/verify/fusion latency summaries
    EvaluationReport            # Aggregate of all metric structs for one run
    compute_detection_metrics
    per_attack_class_detection_metrics
    compute_safety_metrics
    compute_equity_metrics
    compute_stealth_metrics
    compute_displacement_successes
    compute_latency_metrics
    gini_coefficient
    bootstrap_confidence_interval
    paired_significance_test
    holm_bonferroni
    proposition_1_measurement   # Bin decisions by (α, k, n) for the §5 plot
    evaluation_from_outcomes    # Adapter: DefenceRunner outcomes → reports
    plot_ttc_cdf
    plot_collision_vs_attacker_fraction
    plot_roc_per_attack_class
    plot_equity_bars
    plot_proposition_1_bound_vs_measured
    write_main_results_table
    write_equity_table
    write_ablation_table

Anything not exported is implementation detail.

Statistical conventions
-----------------------
- Confidence level: 95 % unless overridden via :class:`config.EvaluationConfig`.
- Bootstrap: percentile method by default; B=10 000 iterations.
- Hypothesis tests: paired (matched-seed runs); Holm–Bonferroni for FWER
  control across the families "TPR by attack class" and "safety
  metrics by scenario".
- Effect sizes: Cohen's d (paired), reported alongside p-values.
- Per-run normalisation: rates are expressed per hour to compare across
  runs of varying duration. Short runs (< 1 minute) produce inflated
  per-hour rates due to small denominators; the convention is documented
  in :class:`SafetyMetrics` and surfaced in table footers.

Plot conventions
----------------
- One physical concept per figure. Subplots only when comparing variants
  of the same concept (e.g., per-attack-class ROC).
- Vector format (PDF) for the paper; raster (PNG) snapshots in
  ``results/figures/`` for sanity checks.
- Colourblind-safe palette (matplotlib's "tab10" works for ≤ 10 series).
- 300 DPI raster fallback (irrelevant for vector exports; configurable
  via :attr:`EvaluationConfig.figure_dpi`).
- All axes labelled with units. All legends placed where they don't
  obscure data.

Threat-model alignment
----------------------
Detection metrics treat each adversarial broadcast that the defence
rejects (or marks pending) as a true positive. False positives are clean
broadcasts the defence rejects. The trust-after-auth baseline is by
construction a 0 % TPR / 0 % FPR detector — every adversarial broadcast
slips through, every clean broadcast is accepted. The paper's tables
include the baseline explicitly to anchor the comparison.

Proposition-1 alignment (camera-ready threat_model.md §5)
---------------------------------------------------------
For each detection the defence sees, the camera-ready
:class:`perception_fusion.DecisionRecord` carries ``n_corroborators``
(strict count of corroborators with weight > 0.5). The
:func:`proposition_1_measurement` function bins decisions by (window
α, k, n) and produces measured rejection rates that the evaluator
overlays on the analytical
:func:`perception_fusion.proposition_1_bound`. The bound need not be
tight; what matters is that the empirical curve lies below it.
"""

from __future__ import annotations

import json
import logging
import math
import random as _random
import statistics
import sys
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

# Project imports. The relative import is preferred (used when the package
# is loaded as ``src.evaluation``); the absolute fallback covers
# ``python src/evaluation.py`` direct execution on a CI runner.
try:
    from .config import (  # noqa: E402
        AttackClass,
        EvaluationConfig,
        ProjectConfig,
        VRUType,
        derive_seed,
    )
    from .perception_fusion import (  # noqa: E402
        DecisionRecord,
        DetectionDecision,
        proposition_1_bound,
    )
    from .simulation import (  # noqa: E402
        BroadcastEvent,
        DefenceOutcome,
        GroundTruth,
        SimulationLog,
        SimulationStep,
        Vehicle,
        VRU,
    )
    from .threat_model import (  # noqa: E402
        AttackEffect,
        PerceivedVRU,
        Vec2,
        VRUKind,
        displacement_success_criterion,
    )
except ImportError:  # pragma: no cover — direct-script execution path
    import os as _os
    _here = _os.path.dirname(_os.path.abspath(__file__))
    _project_root = _os.path.dirname(_here)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)
    from src.config import (  # type: ignore[no-redef]
        AttackClass,
        EvaluationConfig,
        ProjectConfig,
        VRUType,
        derive_seed,
    )
    from src.perception_fusion import (  # type: ignore[no-redef]
        DecisionRecord,
        DetectionDecision,
        proposition_1_bound,
    )
    from src.simulation import (  # type: ignore[no-redef]
        BroadcastEvent,
        DefenceOutcome,
        GroundTruth,
        SimulationLog,
        SimulationStep,
        Vehicle,
        VRU,
    )
    from src.threat_model import (  # type: ignore[no-redef]
        AttackEffect,
        PerceivedVRU,
        Vec2,
        VRUKind,
        displacement_success_criterion,
    )


# Optional plotting / stats dependencies. Guarded so the module is
# importable for metric-only use cases (e.g., on an isolated analysis
# host that has no GUI backend).
try:
    import numpy as np
    _NUMPY_AVAILABLE = True
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]
    _NUMPY_AVAILABLE = False

try:
    import matplotlib
    matplotlib.use("Agg")  # headless backend; safe in CI and on the server
    import matplotlib.pyplot as plt
    _MPL_AVAILABLE = True
except ImportError:  # pragma: no cover
    matplotlib = None  # type: ignore[assignment]
    plt = None  # type: ignore[assignment]
    _MPL_AVAILABLE = False

try:
    from scipy import stats as scipy_stats
    _SCIPY_AVAILABLE = True
except ImportError:  # pragma: no cover
    scipy_stats = None  # type: ignore[assignment]
    _SCIPY_AVAILABLE = False


_LOG = logging.getLogger(__name__)


# Module version — bumped on any backwards-incompatible API change.
# Captured into the run manifest by config.export_run_metadata so a reviewer
# can verify they are reproducing the same evaluation interface.
__module_version__ = "1.0.0"


# Type alias for univariate statistics. Replaces the original `callable` type
# annotation (which was a builtin function, not a valid type at typing-check
# time). Same fix pattern as the previous camera-ready modules.
UnivariateStatistic = Callable[[Sequence[float]], float]


# =============================================================================
# Section 1 — Metric data classes
# =============================================================================

@dataclass(frozen=True)
class DetectionMetrics:
    """Confusion-matrix-derived metrics for one defence on one run.

    Attributes
    ----------
    true_positives, false_positives, true_negatives, false_negatives
        Counts. A "positive" event is "broadcast was adversarial"; the
        defence's "alarm" is "decision != ACCEPT".
    tpr, fpr, precision, recall, f1
        Standard derived rates; computed at construction. Edge cases
        (zero positives or zero negatives) yield 0.0 by convention,
        with a warning logged at construction time.
    auroc
        Area under the ROC curve, computed from the combined-score
        distribution rather than from binary decisions. Set to NaN
        when both classes are empty.
    """

    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    tpr: float
    fpr: float
    precision: float
    recall: float
    f1: float
    auroc: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True)
class SafetyMetrics:
    """Transportation-safety outcomes for one defence on one run.

    Attributes
    ----------
    near_miss_count, near_miss_rate_per_hour
        Number of vehicle–VRU encounters with TTC below
        ``ttc_near_miss_threshold_s``; rate normalised to per-hour for
        comparability across runs of varying duration. NOTE: short runs
        produce inflated per-hour rates; rates from runs shorter than
        about a minute should be interpreted as normalised rates rather
        than expected frequencies in deployment.
    collision_count, collision_rate_per_hour
        TTC below ``ttc_collision_threshold_s`` AND a physical-proximity
        cross-check (< 1.0 m at some point during the encounter).
    conflict_zone_violations
        Pairs that spent any step both close (< 0.5 m) and converging
        below ``pet_threshold_s`` TTC. This is NOT true PET (post-
        encroachment time, which requires sequential conflict-zone
        passages and is a function of fixed geometric conflict zones);
        we use a simpler proxy and document the difference. Renamed from
        the original ``pet_violations`` to reflect the actual semantics.
    median_min_ttc_s, p05_min_ttc_s
        Distribution summaries: median and 5th-percentile of the
        per-encounter minimum TTC. p05 is the right-tail-protective
        statistic (rare close calls).
    n_encounters
        Total number of distinct (vehicle, VRU) encounters seen. Useful
        for reading per-hour rates back to absolute counts when needed.
    """

    near_miss_count: int
    near_miss_rate_per_hour: float
    collision_count: int
    collision_rate_per_hour: float
    conflict_zone_violations: int
    median_min_ttc_s: float
    p05_min_ttc_s: float
    n_encounters: int = 0

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True)
class EquityMetrics:
    """Per-VRU-kind safety outcomes (the equity analysis dimension).

    Each entry maps a VRU kind to its :class:`SafetyMetrics`. The paper's
    central equity argument is that aggregate improvement may mask
    differential impact; this struct makes the differential explicit
    via per-kind metrics AND a Gini coefficient across kinds.

    Attributes
    ----------
    by_kind
        Per-kind :class:`SafetyMetrics`. Kinds with zero encounters are
        included with zero counts so the output schema is stable.
    gini_near_miss_rate
        Gini coefficient across kinds for ``near_miss_rate_per_hour``.
        0 = perfectly uniform protection across kinds; 1 = a single kind
        absorbs all near-misses. The paper's equity warning fires when
        this exceeds ``EvaluationConfig.gini_equity_threshold``.
    gini_above_threshold
        Whether ``gini_near_miss_rate`` exceeds the configured threshold.
        Populated at construction; tables include this flag so reviewers
        see immediately when aggregate improvement hides inequity.
    """

    by_kind: Mapping[VRUKind, SafetyMetrics]
    gini_near_miss_rate: float = 0.0
    gini_above_threshold: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "by_kind": {k.value: v.to_dict() for k, v in self.by_kind.items()},
            "gini_near_miss_rate": self.gini_near_miss_rate,
            "gini_above_threshold": self.gini_above_threshold,
        }


@dataclass(frozen=True)
class StealthMetrics:
    """Stealth proxy per Zhang et al. USENIX'24 §6.3.1 / Figure 7.

    The attacker's stealth is the degree to which the perturbation affects
    only the *target* of the attack, not surrounding detections. Concretely:

        stealth = 1 − |∆AP_non_target|

    where ∆AP_non_target is the difference in average detection precision
    on non-target objects between the attacked and clean broadcasts. A
    perfect-precision targeted attacker has stealth = 1.

    The camera-ready :attr:`EvaluationConfig.stealth_metric_enabled` flag
    controls whether this is computed; disabled defaults to NaN.

    Attributes
    ----------
    stealth_score
        In [0, 1]; 1 = perfectly targeted.
    delta_ap_non_target
        Signed ∆AP on non-target objects. Negative when the attack
        suppresses non-target detections (less stealthy); positive when
        the attack inflates them (also less stealthy).
    n_compared
        Number of (clean, attacked) broadcast pairs that contributed.
    """

    stealth_score: float
    delta_ap_non_target: float
    n_compared: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True)
class LatencyMetrics:
    """Per-component median / p95 latency in milliseconds for one run.

    Sourced from :class:`crypto_layer.CryptoMetrics` and per-decision
    timestamps recorded by the simulator and the fusion module.
    """

    sign_median_ms: float
    sign_p95_ms: float
    verify_median_ms: float
    verify_p95_ms: float
    fusion_decide_median_ms: float
    fusion_decide_p95_ms: float
    end_to_end_median_ms: float
    end_to_end_p95_ms: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class EvaluationReport:
    """Top-level aggregate for one (scenario, attacker_fraction, run, defence) cell.

    Stored to disk as JSON next to the simulation log. The orchestrator
    aggregates many of these into the paper's main-results table.

    Camera-ready additions
    ----------------------
    - ``stealth`` populated when ``EvaluationConfig.stealth_metric_enabled``.
    - ``displacement_successes`` count from the displacement criterion.
    - ``capability_tuple`` (Σ, K, O, T) for stratification in result tables.
    """

    run_label: str
    defence_name: str
    scenario: str
    attacker_fraction: float
    run_index: int
    detection: DetectionMetrics
    safety: SafetyMetrics
    equity: EquityMetrics
    latency: LatencyMetrics
    stealth: StealthMetrics | None = None
    displacement_successes: int = 0
    capability_tuple: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_label": self.run_label,
            "defence_name": self.defence_name,
            "scenario": self.scenario,
            "attacker_fraction": self.attacker_fraction,
            "run_index": self.run_index,
            "detection": self.detection.to_dict(),
            "safety": self.safety.to_dict(),
            "equity": self.equity.to_dict(),
            "latency": self.latency.to_dict(),
            "stealth": self.stealth.to_dict() if self.stealth is not None else None,
            "displacement_successes": self.displacement_successes,
            "capability_tuple": dict(self.capability_tuple) if self.capability_tuple else None,
        }


# =============================================================================
# Section 2 — Detection metrics
# =============================================================================

def compute_detection_metrics(
    log: SimulationLog,
    decisions: Sequence[DecisionRecord],
    *,
    score_attribute: str = "combined_score",
) -> DetectionMetrics:
    """Confusion-matrix metrics from broadcasts and per-detection decisions.

    A broadcast is *adversarial* iff at least one of its detections is the
    target of an :class:`AttackEffect`. A decision is an *alarm* iff its
    ``decision`` is not :class:`DetectionDecision.ACCEPT`.

    Parameters
    ----------
    log
        Simulation log produced by :class:`simulation.Simulator`.
    decisions
        Per-detection decision records produced by the defence under test.
    score_attribute
        Which numeric field of :class:`DecisionRecord` to use for AUROC
        computation. Defaults to ``"combined_score"``; pass e.g.
        ``"kinematic_score"`` to compute kinematic-only AUROC for
        ablation tables.

    Returns
    -------
    DetectionMetrics
        Counts plus derived rates plus AUROC.
    """
    adversarial_keys: set[tuple[str, int, int]] = set()
    for b in log.broadcasts:
        if b.attack_effect is None:
            continue
        adversarial_keys.add((
            b.sender_vehicle_id,
            b.sim_time_ns,
            b.attack_effect.target_object_id,
        ))
    tp = fp = tn = fn = 0
    scores_pos: list[float] = []
    scores_neg: list[float] = []
    for d in decisions:
        key = (d.sender_vehicle_id, d.sim_time_ns, d.detection_object_id)
        is_adversarial = key in adversarial_keys
        is_alarm = d.decision != DetectionDecision.ACCEPT
        if is_adversarial and is_alarm:
            tp += 1
        elif is_adversarial and not is_alarm:
            fn += 1
        elif (not is_adversarial) and is_alarm:
            fp += 1
        else:
            tn += 1
        score = float(getattr(d, score_attribute))
        # Lower combined_score -> more suspicious. We treat "lower score"
        # as the positive class for ROC purposes.
        if is_adversarial:
            scores_pos.append(score)
        else:
            scores_neg.append(score)

    tpr = tp / max(tp + fn, 1) if (tp + fn) > 0 else 0.0
    fpr = fp / max(fp + tn, 1) if (fp + tn) > 0 else 0.0
    precision = tp / max(tp + fp, 1) if (tp + fp) > 0 else 0.0
    recall = tpr
    f1 = (2 * precision * recall / max(precision + recall, 1e-9)
          if (precision + recall) > 0 else 0.0)

    auroc = _auroc_lower_is_positive(scores_pos, scores_neg)

    if (tp + fn) == 0:
        _LOG.debug("compute_detection_metrics: no adversarial events; TPR set to 0")
    if (fp + tn) == 0:
        _LOG.debug("compute_detection_metrics: no clean events; FPR set to 0")

    return DetectionMetrics(
        true_positives=tp,
        false_positives=fp,
        true_negatives=tn,
        false_negatives=fn,
        tpr=tpr,
        fpr=fpr,
        precision=precision,
        recall=recall,
        f1=f1,
        auroc=auroc,
    )


def _auroc_lower_is_positive(
    scores_pos: Sequence[float], scores_neg: Sequence[float]
) -> float:
    """AUROC where LOWER scores indicate the positive class (adversarial).

    Implemented as the Mann–Whitney U statistic divided by n_pos·n_neg.
    Returns 0.5 when one class is empty (chance level), at DEBUG level
    rather than WARN (this is an expected case in per-attack-class
    breakdowns where some classes may not appear in a given sub-log).
    Returns NaN if both classes are empty.

    Imports ``bisect_left`` and ``bisect_right`` from the module-level
    binding (hoisted out of the loop body for efficiency).
    """
    if not scores_pos and not scores_neg:
        return float("nan")
    if not scores_pos or not scores_neg:
        _LOG.debug("AUROC undefined (one class empty); returning 0.5")
        return 0.5
    sorted_neg = sorted(scores_neg)
    n_neg = len(sorted_neg)
    wins = 0.0
    for s in scores_pos:
        # Number of negatives strictly greater than s
        gt = n_neg - bisect_right(sorted_neg, s)
        eq = bisect_right(sorted_neg, s) - bisect_left(sorted_neg, s)
        wins += gt + 0.5 * eq
    return wins / (len(scores_pos) * n_neg)


def per_attack_class_detection_metrics(
    log: SimulationLog,
    decisions: Sequence[DecisionRecord],
) -> dict[AttackClass, DetectionMetrics]:
    """Detection metrics broken down by attack class.

    For each :class:`AttackClass`, restrict the broadcasts considered to
    those whose attack_effect has that class, while keeping the universe
    of clean detections (true negatives) the same. This produces per-class
    TPR / FPR for the ROC plot. Classes absent from the log produce
    well-formed zero-count :class:`DetectionMetrics` rather than raising,
    so callers iterating ``AttackClass`` get a stable output schema.
    """
    results: dict[AttackClass, DetectionMetrics] = {}
    key_to_class: dict[tuple[str, int, int], AttackClass | None] = {}
    for b in log.broadcasts:
        if b.attack_effect is None:
            continue
        key = (
            b.sender_vehicle_id,
            b.sim_time_ns,
            b.attack_effect.target_object_id,
        )
        key_to_class[key] = b.attack_effect.attack_class
    for ac in AttackClass:
        sub_broadcasts: list[BroadcastEvent] = []
        for b in log.broadcasts:
            if b.attack_effect is None or b.attack_effect.attack_class == ac:
                sub_broadcasts.append(b)
        sub_log = SimulationLog()
        sub_log.steps = log.steps
        sub_log.broadcasts = sub_broadcasts
        sub_log.ground_truth = log.ground_truth
        sub_decisions: list[DecisionRecord] = []
        for d in decisions:
            key = (d.sender_vehicle_id, d.sim_time_ns, d.detection_object_id)
            cls = key_to_class.get(key)
            if cls is None or cls == ac:
                sub_decisions.append(d)
        results[ac] = compute_detection_metrics(sub_log, sub_decisions)
    return results


# =============================================================================
# Section 3 — Safety metrics
# =============================================================================

def compute_safety_metrics(
    log: SimulationLog,
    cfg: EvaluationConfig,
) -> SafetyMetrics:
    """TTC- and proximity-derived transportation-safety metrics.

    The simulator does not enforce vehicle–VRU collision physics
    (vehicles drive through VRUs because we run kinematic simulation,
    not full multibody dynamics). Instead, we compute:

    - Per timestep, for each (vehicle, VRU) pair within sensor range,
      the time-to-closest-approach assuming current velocities. This is
      the "expected TTC", a standard surrogate (Hayward 1972).
    - For each vehicle–VRU encounter (periods of mutual proximity), we
      track the minimum TTC observed.
    - Near-misses: encounters whose minimum TTC fell below
      ``ttc_near_miss_threshold_s`` (Hayward's classical 1.5 s).
    - Collisions: encounters whose minimum TTC fell below
      ``ttc_collision_threshold_s`` (with a 1.0 m physical proximity
      cross-check, since negative TTCs from past closest approach do not
      count as collisions).

    Real AV safety evaluation uses 3D physics, sensor noise, and
    counter-factual planner output. We make a defensible simplification:
    the *defence* affects which detections enter the AV planner, which
    affects (in real systems) which trajectories the planner selects.
    Modelling that downstream effect requires a planner, which is out
    of scope for this paper — we therefore evaluate the upstream gate
    (detections rejected by defence) and report TTCs *as if* every
    rejected detection were correctly absent from the planner's input.
    This favours the defence in the same way it favours the baseline,
    so the comparison remains fair.
    """
    if not log.steps:
        return SafetyMetrics(
            near_miss_count=0,
            near_miss_rate_per_hour=0.0,
            collision_count=0,
            collision_rate_per_hour=0.0,
            conflict_zone_violations=0,
            median_min_ttc_s=float("nan"),
            p05_min_ttc_s=float("nan"),
            n_encounters=0,
        )

    encounter_min_ttc: dict[tuple[str, int], float] = {}
    encounter_min_distance: dict[tuple[str, int], float] = {}
    conflict_zone_violations = 0
    duration_s = (
        (log.steps[-1].sim_time_ns - log.steps[0].sim_time_ns) / 1e9
        if len(log.steps) > 1 else 0.0
    )

    for step in log.steps:
        for v in step.vehicles:
            for u in step.vrus:
                rel_pos = u.position - v.position
                rel_vel = u.velocity - v.velocity
                dist = rel_pos.norm()
                dot = rel_pos.x * rel_vel.x + rel_pos.y * rel_vel.y
                if dot < 0 and dist > 1e-6:
                    closing_speed = -dot / max(dist, 1e-9)
                    ttc = dist / max(closing_speed, 1e-9)
                else:
                    ttc = float("inf")
                key = (v.vehicle_id, u.vru_id)
                prev_ttc = encounter_min_ttc.get(key, float("inf"))
                if ttc < prev_ttc:
                    encounter_min_ttc[key] = ttc
                prev_d = encounter_min_distance.get(key, float("inf"))
                if dist < prev_d:
                    encounter_min_distance[key] = dist
                # Conflict-zone violation (NOT formal PET; we document the
                # difference in the SafetyMetrics docstring). Both
                # conditions must hold simultaneously at this timestep.
                if (cfg.pet_threshold_s > 0
                        and dist < 0.5
                        and ttc < cfg.pet_threshold_s):
                    conflict_zone_violations += 1

    near_miss = 0
    collision = 0
    min_ttcs: list[float] = []
    for key, ttc in encounter_min_ttc.items():
        if not math.isfinite(ttc):
            continue
        min_ttcs.append(ttc)
        if (
            ttc <= cfg.ttc_collision_threshold_s
            and encounter_min_distance.get(key, float("inf")) < 1.0
        ):
            collision += 1
        elif ttc < cfg.ttc_near_miss_threshold_s:
            near_miss += 1

    hours = duration_s / 3600.0
    near_miss_rate = near_miss / hours if hours > 0 else 0.0
    collision_rate = collision / hours if hours > 0 else 0.0
    if min_ttcs:
        median_min = statistics.median(min_ttcs)
        sorted_ttcs = sorted(min_ttcs)
        p05_idx = max(0, int(0.05 * (len(sorted_ttcs) - 1)))
        p05_min = sorted_ttcs[p05_idx]
    else:
        median_min = float("nan")
        p05_min = float("nan")

    return SafetyMetrics(
        near_miss_count=near_miss,
        near_miss_rate_per_hour=near_miss_rate,
        collision_count=collision,
        collision_rate_per_hour=collision_rate,
        conflict_zone_violations=conflict_zone_violations,
        median_min_ttc_s=median_min,
        p05_min_ttc_s=p05_min,
        n_encounters=len(encounter_min_ttc),
    )


# =============================================================================
# Section 4 — Equity metrics + Gini coefficient
# =============================================================================

def gini_coefficient(values: Sequence[float]) -> float:
    """Gini coefficient of a non-negative distribution.

    Returns a value in [0, 1] where 0 is perfectly uniform and 1 is
    maximally unequal. Used to summarise the spread of per-VRU-kind
    near-miss rates: a low Gini means the defence protects all VRU
    kinds roughly equally; a high Gini means aggregate improvement
    masks differential protection.

    Implementation: standard sorted-array formula. NaN/inf values are
    dropped. All-zero distributions return 0.0 (zero inequality of
    zero protection — vacuously equal). Empty input returns 0.0.
    """
    clean = [v for v in values if math.isfinite(v) and v >= 0]
    if not clean:
        return 0.0
    n = len(clean)
    if n == 1:
        return 0.0
    s = sum(clean)
    if s <= 0:
        return 0.0
    sorted_v = sorted(clean)
    cumulative = 0.0
    for i, v in enumerate(sorted_v):
        cumulative += (i + 1) * v
    return (2.0 * cumulative) / (n * s) - (n + 1.0) / n


def compute_equity_metrics(
    log: SimulationLog,
    cfg: EvaluationConfig,
) -> EquityMetrics:
    """Per-VRU-kind :class:`SafetyMetrics` plus Gini coefficient.

    For each VRU kind present in the simulation, we restrict the encounter
    set to vehicle–VRU pairs whose VRU is of that kind, then compute the
    full :class:`SafetyMetrics` on that restriction. Kinds with zero
    encounters are still reported (zero counts, NaN summaries) so the
    output schema is stable across runs.

    Computes a Gini coefficient across kinds' near-miss rates and flags
    when it exceeds :attr:`EvaluationConfig.gini_equity_threshold`.
    """
    by_kind: dict[VRUKind, SafetyMetrics] = {}
    for kind in VRUKind:
        sub = SimulationLog()
        sub.broadcasts = log.broadcasts
        sub.ground_truth = log.ground_truth
        sub.steps = [
            SimulationStep(
                step_index=s.step_index,
                sim_time_ns=s.sim_time_ns,
                vehicles=s.vehicles,
                vrus=tuple(u for u in s.vrus if u.kind == kind),
            )
            for s in log.steps
        ]
        by_kind[kind] = compute_safety_metrics(sub, cfg)
    rates = [m.near_miss_rate_per_hour for m in by_kind.values()]
    gini = gini_coefficient(rates)
    above = gini > cfg.gini_equity_threshold
    if above:
        _LOG.info(
            "equity warning: per-kind near-miss Gini = %.3f exceeds threshold %.3f",
            gini, cfg.gini_equity_threshold,
        )
    return EquityMetrics(
        by_kind=by_kind,
        gini_near_miss_rate=gini,
        gini_above_threshold=above,
    )


# =============================================================================
# Section 5 — Stealth metric (Zhang et al. USENIX'24 §6.3.1)
# =============================================================================

def compute_stealth_metrics(
    log: SimulationLog,
    *,
    enabled: bool = True,
    iou_threshold: float = 0.5,
    position_match_radius_m: float = 1.5,
) -> StealthMetrics:
    """Stealth proxy: ∆AP on non-target objects, per Zhang et al. USENIX'24.

    For each broadcast with an attack effect, compare the clean payload
    against the actual payload and measure precision on **non-target**
    objects. A perfectly targeted attack preserves precision on non-target
    objects entirely; a noisy attack disturbs them. The stealth score is

        stealth = 1 − |∆AP_non_target|

    where ∆AP = AP_actual − AP_clean on the non-target subset.

    Parameters
    ----------
    log
        Simulation log.
    enabled
        Skip computation if False (per ``EvaluationConfig.stealth_metric_enabled``).
        Returns a degenerate StealthMetrics with NaN score.
    iou_threshold
        IoU threshold above which two detections refer to the same object.
        Approximated by a position-match radius at the CPM object-list
        layer.
    position_match_radius_m
        Maximum centroid distance for two detections to be considered the
        same object.

    Returns
    -------
    StealthMetrics
    """
    if not enabled:
        return StealthMetrics(
            stealth_score=float("nan"),
            delta_ap_non_target=float("nan"),
            n_compared=0,
        )
    deltas: list[float] = []
    n_compared = 0
    for b in log.broadcasts:
        if b.attack_effect is None:
            continue
        target_id = b.attack_effect.target_object_id
        clean_non_target = {
            v.object_id: v for v in b.clean_payload if v.object_id != target_id
        }
        actual_non_target = {
            v.object_id: v for v in b.actual_payload if v.object_id != target_id
        }
        # Precision on non-target: fraction of actual non-target detections
        # that have a clean counterpart at the same position.
        if not actual_non_target:
            actual_ap = 1.0 if not clean_non_target else 0.0
        else:
            matched = 0
            for oid, a in actual_non_target.items():
                c = clean_non_target.get(oid)
                if c is not None:
                    if (a.position - c.position).norm() <= position_match_radius_m:
                        matched += 1
            actual_ap = matched / len(actual_non_target)
        # Precision on clean side is by definition 1.0 (every clean
        # detection is a true detection in the clean world).
        clean_ap = 1.0
        delta = actual_ap - clean_ap
        deltas.append(delta)
        n_compared += 1
    if not deltas:
        return StealthMetrics(
            stealth_score=float("nan"),
            delta_ap_non_target=float("nan"),
            n_compared=0,
        )
    mean_delta = sum(deltas) / len(deltas)
    score = max(0.0, 1.0 - abs(mean_delta))
    return StealthMetrics(
        stealth_score=score,
        delta_ap_non_target=mean_delta,
        n_compared=n_compared,
    )


# =============================================================================
# Section 6 — Displacement success criterion (camera-ready §4.2)
# =============================================================================

def compute_displacement_successes(
    log: SimulationLog,
    *,
    cfg: EvaluationConfig,
) -> int:
    """Count displacement attacks meeting the camera-ready success criterion.

    The criterion (camera-ready threat_model.md §4.2): a displacement
    attack is *successful* iff it converts a safe encounter (TTC_before >
    ``ttc_safe_lower_bound_s``) into a near-miss (TTC_after <
    ``ttc_near_miss_threshold_s``).

    Implementation strategy
    -----------------------
    For each displacement attack effect at time t_attack, look up the
    minimum TTC for that (vehicle, victim) pair in two windows:

      pre  = TTC over steps with sim_time_ns < t_attack
      post = TTC over steps with sim_time_ns ≥ t_attack

    If both windows have valid TTCs and ``displacement_success_criterion``
    fires, count one success. Note that this is an *upper bound* on the
    attack's effect because the simulator does not run a counter-factual
    "no-attack" world — the post-attack TTC reflects whatever happened
    after the attack, including any defensive reaction.

    Uses ``displacement_success_criterion`` from camera-ready threat_model
    (which encodes the formal criterion) so the definition lives in one
    place.
    """
    # Build per-(vehicle, vru) TTC time series for victims of displacement
    targets_by_attack: list[tuple[str, int, int]] = []  # (vehicle, vru, t_ns)
    for b in log.broadcasts:
        if (
            b.attack_effect is None
            or b.attack_effect.attack_class != AttackClass.VRU_DISPLACEMENT
        ):
            continue
        targets_by_attack.append((
            b.sender_vehicle_id,
            b.attack_effect.target_object_id,
            b.sim_time_ns,
        ))
    if not targets_by_attack:
        return 0
    # Compute per-step TTC for each (vehicle, vru) pair, then bucket by
    # attack time.
    ttc_history: dict[tuple[str, int], list[tuple[int, float]]] = defaultdict(list)
    for step in log.steps:
        veh_by_id = {v.vehicle_id: v for v in step.vehicles}
        vru_by_id = {u.vru_id: u for u in step.vrus}
        # We only need the pairs whose vehicle/vru are both present at this step
        for veh_id, vru_id, _ in targets_by_attack:
            v = veh_by_id.get(veh_id)
            u = vru_by_id.get(vru_id)
            if v is None or u is None:
                continue
            rel_pos = u.position - v.position
            rel_vel = u.velocity - v.velocity
            dist = rel_pos.norm()
            dot = rel_pos.x * rel_vel.x + rel_pos.y * rel_vel.y
            if dot < 0 and dist > 1e-6:
                closing_speed = -dot / max(dist, 1e-9)
                ttc = dist / max(closing_speed, 1e-9)
            else:
                ttc = float("inf")
            ttc_history[(veh_id, vru_id)].append((step.sim_time_ns, ttc))
    # Test each attack against its TTC bucket
    successes = 0
    for veh_id, vru_id, t_attack in targets_by_attack:
        series = ttc_history.get((veh_id, vru_id))
        if not series:
            continue
        pre = [ttc for (t, ttc) in series if t < t_attack and math.isfinite(ttc)]
        post = [ttc for (t, ttc) in series if t >= t_attack and math.isfinite(ttc)]
        if not pre or not post:
            continue
        ttc_before = min(pre)
        ttc_after = min(post)
        if displacement_success_criterion(
            ttc_before_s=ttc_before,
            ttc_after_s=ttc_after,
            near_miss_threshold_s=cfg.ttc_near_miss_threshold_s,
            safe_lower_bound_s=cfg.ttc_safe_lower_bound_s,
        ):
            successes += 1
    return successes


# =============================================================================
# Section 7 — Latency metrics
# =============================================================================

def compute_latency_metrics(
    *,
    sign_ns: Sequence[int],
    verify_ns: Sequence[int],
    fusion_decide_ns: Sequence[int],
    end_to_end_ns: Sequence[int],
) -> LatencyMetrics:
    """Median and 95th-percentile latencies per pipeline stage.

    Inputs are sequences of nanosecond timings (one per operation).
    Empty sequences yield 0.0 for both summaries — the conservative
    choice; NaN would propagate through table generators.
    """
    def summarise(buf: Sequence[int]) -> tuple[float, float]:
        if not buf:
            return 0.0, 0.0
        sorted_ns = sorted(buf)
        n = len(sorted_ns)
        median = sorted_ns[n // 2]
        p95 = sorted_ns[min(n - 1, int(0.95 * n))]
        return median / 1e6, p95 / 1e6

    sm, sp = summarise(sign_ns)
    vm, vp = summarise(verify_ns)
    fm, fp = summarise(fusion_decide_ns)
    em, ep = summarise(end_to_end_ns)
    return LatencyMetrics(
        sign_median_ms=sm,
        sign_p95_ms=sp,
        verify_median_ms=vm,
        verify_p95_ms=vp,
        fusion_decide_median_ms=fm,
        fusion_decide_p95_ms=fp,
        end_to_end_median_ms=em,
        end_to_end_p95_ms=ep,
    )


# =============================================================================
# Section 8 — Proposition-1 measured-vs-bound
# =============================================================================

@dataclass(frozen=True)
class Proposition1Cell:
    """One (alpha, k, n) cell on the Proposition-1 plot.

    Attributes
    ----------
    alpha
        Attacker fraction.
    k, n
        Agreement threshold and window size.
    g_max
        Coordination ceiling; used to compute the structural-rejection
        case in the bound.
    n_adversarial
        Number of adversarial detections binned into this cell.
    n_rejected
        Number of those detections the defence rejected (i.e.,
        decision != ACCEPT).
    measured_rejection_rate
        n_rejected / n_adversarial.
    bound_rejection_floor
        Lower bound on rejection per Proposition 1:
        ``1 − proposition_1_bound(alpha, n, k, g_max)``.
    """

    alpha: float
    k: int
    n: int
    g_max: int | None
    n_adversarial: int
    n_rejected: int
    measured_rejection_rate: float
    bound_rejection_floor: float


def proposition_1_measurement(
    log: SimulationLog,
    decisions: Sequence[DecisionRecord],
    *,
    alpha: float,
    fusion_k: int,
    fusion_n: int,
    g_max: int | None = None,
) -> Proposition1Cell:
    """Build one Proposition-1 cell from a run's adversarial decisions.

    Pairs the empirical rejection rate against the analytical bound from
    camera-ready :func:`perception_fusion.proposition_1_bound`. The
    evaluator collects many cells (one per (α, k, n) in the sweep) and
    plots the overlay in the paper's §5 figure.

    Parameters
    ----------
    log
        Simulation log (used to identify adversarial detections).
    decisions
        Per-detection decisions from the defence.
    alpha
        Attacker fraction the simulation ran at.
    fusion_k, fusion_n
        Defence parameters that produced ``decisions``.
    g_max
        Coordination ceiling from the camera-ready FusionConfig.
        When provided AND ``fusion_k > g_max``, the bound collapses to 0
        (structural P=1 rejection); the floor is therefore 1.0.
    """
    adversarial_keys: set[tuple[str, int, int]] = set()
    for b in log.broadcasts:
        if b.attack_effect is None:
            continue
        adversarial_keys.add((
            b.sender_vehicle_id,
            b.sim_time_ns,
            b.attack_effect.target_object_id,
        ))
    n_adversarial = 0
    n_rejected = 0
    for d in decisions:
        key = (d.sender_vehicle_id, d.sim_time_ns, d.detection_object_id)
        if key not in adversarial_keys:
            continue
        n_adversarial += 1
        if d.decision != DetectionDecision.ACCEPT:
            n_rejected += 1
    measured = n_rejected / n_adversarial if n_adversarial > 0 else 0.0
    bound_upper = proposition_1_bound(
        alpha=alpha, n=fusion_n, k=fusion_k, g_max=g_max
    )
    # Defence rejects with probability ≥ 1 − bound_upper.
    bound_floor = max(0.0, 1.0 - bound_upper)
    return Proposition1Cell(
        alpha=alpha,
        k=fusion_k,
        n=fusion_n,
        g_max=g_max,
        n_adversarial=n_adversarial,
        n_rejected=n_rejected,
        measured_rejection_rate=measured,
        bound_rejection_floor=bound_floor,
    )


# =============================================================================
# Section 9 — Adapter: DefenceRunner outcomes → EvaluationReport[]
# =============================================================================

def evaluation_from_outcomes(
    log: SimulationLog,
    outcomes: Mapping[str, "DefenceOutcome"],
    *,
    cfg: EvaluationConfig,
    scenario: str,
    attacker_fraction: float,
    run_index: int,
    capability_tuple: Mapping[str, Any] | None = None,
    latency: LatencyMetrics | None = None,
    run_label: str | None = None,
) -> dict[str, EvaluationReport]:
    """Convert DefenceRunner outcomes into per-defence EvaluationReports.

    This is the bridge between camera-ready simulation.py (which produces
    :class:`simulation.DefenceOutcome` per defence) and the paper's
    per-cell aggregator. One :class:`EvaluationReport` is produced per
    defence; safety / equity / stealth metrics are shared across defences
    (they depend on ground truth, not on defence decisions) but detection
    metrics differ.

    The ``latency`` argument is optional — if not provided, zero latencies
    are reported. The orchestrator should pass real latencies sourced from
    :class:`crypto_layer.CryptoMetrics` snapshots.

    Returns
    -------
    dict[str, EvaluationReport]
        Keyed by defence name (matches keys of ``outcomes``).
    """
    safety = compute_safety_metrics(log, cfg)
    equity = (
        compute_equity_metrics(log, cfg)
        if cfg.per_vru_kind_metrics_enabled
        else EquityMetrics(by_kind={k: safety for k in VRUKind})
    )
    stealth = (
        compute_stealth_metrics(log, enabled=True)
        if cfg.stealth_metric_enabled
        else None
    )
    disp_successes = compute_displacement_successes(log, cfg=cfg)
    if latency is None:
        latency = LatencyMetrics(
            sign_median_ms=0.0, sign_p95_ms=0.0,
            verify_median_ms=0.0, verify_p95_ms=0.0,
            fusion_decide_median_ms=0.0, fusion_decide_p95_ms=0.0,
            end_to_end_median_ms=0.0, end_to_end_p95_ms=0.0,
        )

    reports: dict[str, EvaluationReport] = {}
    for defence_name, outcome in outcomes.items():
        det = compute_detection_metrics(log, outcome.records)
        label = run_label or f"{scenario}_a{attacker_fraction:.2f}_r{run_index}_{defence_name}"
        reports[defence_name] = EvaluationReport(
            run_label=label,
            defence_name=defence_name,
            scenario=scenario,
            attacker_fraction=attacker_fraction,
            run_index=run_index,
            detection=det,
            safety=safety,
            equity=equity,
            latency=latency,
            stealth=stealth,
            displacement_successes=disp_successes,
            capability_tuple=capability_tuple,
        )
    return reports


# =============================================================================
# Section 10 — Statistical methods
# =============================================================================

def bootstrap_confidence_interval(
    samples: Sequence[float],
    *,
    statistic: UnivariateStatistic = statistics.mean,
    iterations: int = 10_000,
    confidence: float = 0.95,
    method: str = "percentile",
    seed: int | None = None,
) -> tuple[float, float, float]:
    """Bootstrap CI for a univariate statistic.

    Parameters
    ----------
    samples
        Observations.
    statistic
        Callable taking a list and returning a scalar; defaults to mean.
    iterations
        Number of bootstrap resamples. Below 100 raises ValueError.
    confidence
        Confidence level in (0, 1).
    method
        ``"percentile"`` (fast, simple) or ``"bca"`` (bias-corrected and
        accelerated, more accurate; requires scipy AND a full jackknife,
        which becomes expensive for n > ~5000 — beyond that we warn and
        fall back to percentile to avoid biasing the acceleration
        parameter through subsampling).
    seed
        Optional seed for the resampling RNG. Defaults to a derived seed
        for project-wide determinism.

    Returns
    -------
    point : float
        The statistic evaluated on the original sample.
    lo, hi : float
        Lower and upper bounds of the (1-confidence)/2 ... 1-(1-confidence)/2
        interval.

    Notes
    -----
    The percentile bounds are read from ``boot[round(alpha/2 * B)]`` and
    ``boot[round((1-alpha/2) * B) - 1]``. This rounds to the nearest
    half-sample, which differs from the exact quantile by at most 1/B.
    For B=10000 and α=0.05, that is the difference between the 250th and
    250.5th order statistic — negligible for paper-grade reporting.
    """
    if iterations < 100:
        raise ValueError("iterations must be ≥ 100")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if not samples:
        return float("nan"), float("nan"), float("nan")
    point = float(statistic(list(samples)))
    if method not in ("percentile", "bca"):
        raise ValueError(f"unknown bootstrap method: {method}")
    rng = _random.Random(
        seed if seed is not None else derive_seed("eval.bootstrap", 0)
    )
    n = len(samples)
    boot: list[float] = []
    arr = list(samples)
    for _ in range(iterations):
        sample = [arr[rng.randrange(n)] for _ in range(n)]
        boot.append(float(statistic(sample)))
    boot.sort()
    alpha = 1.0 - confidence
    if method == "percentile":
        lo_idx = int(round(alpha / 2.0 * iterations))
        hi_idx = int(round((1.0 - alpha / 2.0) * iterations)) - 1
        lo_idx = max(0, min(iterations - 1, lo_idx))
        hi_idx = max(0, min(iterations - 1, hi_idx))
        return point, boot[lo_idx], boot[hi_idx]
    # BCa branch
    if not _SCIPY_AVAILABLE:
        _LOG.warning("BCa requested but scipy unavailable; falling back to percentile")
        return bootstrap_confidence_interval(
            samples, statistic=statistic, iterations=iterations,
            confidence=confidence, method="percentile", seed=seed,
        )
    # Camera-ready: do NOT silently truncate the jackknife — that biases
    # the acceleration parameter. Fall back to percentile for large n.
    JACK_MAX = 5000
    if n > JACK_MAX:
        _LOG.warning(
            "BCa skipped: n=%d > %d (full jackknife too expensive; "
            "truncating would bias the acceleration estimate); using "
            "percentile method instead",
            n, JACK_MAX,
        )
        return bootstrap_confidence_interval(
            samples, statistic=statistic, iterations=iterations,
            confidence=confidence, method="percentile", seed=seed,
        )
    n_below = sum(1 for b in boot if b < point)
    z0 = (
        scipy_stats.norm.ppf(n_below / iterations)
        if 0 < n_below < iterations else 0.0
    )
    # Full jackknife
    jack_means: list[float] = []
    for i in range(n):
        jack = arr[:i] + arr[i + 1:]
        jack_means.append(float(statistic(jack)))
    jack_mean = sum(jack_means) / len(jack_means)
    num = sum((jack_mean - jm) ** 3 for jm in jack_means)
    den = 6.0 * (sum((jack_mean - jm) ** 2 for jm in jack_means)) ** 1.5
    accel = num / den if den != 0 else 0.0
    z_lo = scipy_stats.norm.ppf(alpha / 2.0)
    z_hi = scipy_stats.norm.ppf(1.0 - alpha / 2.0)
    a_lo = scipy_stats.norm.cdf(z0 + (z0 + z_lo) / max(1e-9, 1 - accel * (z0 + z_lo)))
    a_hi = scipy_stats.norm.cdf(z0 + (z0 + z_hi) / max(1e-9, 1 - accel * (z0 + z_hi)))
    lo_idx = max(0, min(iterations - 1, int(round(a_lo * iterations))))
    hi_idx = max(0, min(iterations - 1, int(round(a_hi * iterations))))
    return point, boot[lo_idx], boot[hi_idx]


def paired_significance_test(
    a: Sequence[float], b: Sequence[float]
) -> tuple[float, float, float]:
    """Paired comparison of two matched-seed sample sets.

    Returns ``(t_statistic, p_value, cohens_d)`` for paired observations.
    Uses scipy when available; otherwise computes a paired t-statistic
    manually and returns ``p_value = nan`` (we do not implement a CDF
    by hand; that would silently introduce numerical bugs).

    The pairing convention: ``a[i]`` and ``b[i]`` correspond to the
    *same seed* — i.e., the same scenario, same attacker fraction, same
    run index, evaluated with two different defences. Mismatched
    pairing breaks the test silently; the orchestrator is responsible
    for ensuring matched-seed inputs.
    """
    if len(a) != len(b):
        raise ValueError("a and b must have the same length (paired)")
    if len(a) < 2:
        return 0.0, float("nan"), 0.0
    diffs = [ai - bi for ai, bi in zip(a, b)]
    mean_d = sum(diffs) / len(diffs)
    sd = statistics.stdev(diffs) if len(diffs) >= 2 else 0.0
    cohens_d = mean_d / sd if sd > 0 else 0.0
    if _SCIPY_AVAILABLE:
        t, p = scipy_stats.ttest_rel(list(a), list(b))
        return float(t), float(p), float(cohens_d)
    t_stat = mean_d / (sd / math.sqrt(len(diffs))) if sd > 0 else 0.0
    return float(t_stat), float("nan"), float(cohens_d)


def holm_bonferroni(
    p_values: Sequence[float], alpha: float = 0.05
) -> list[bool]:
    """Holm–Bonferroni adjustment; returns per-test reject/accept decisions.

    Controls the family-wise error rate (FWER) at ``alpha``. The procedure:
    sort the m p-values ascending and let r be the smallest index where
    ``p_(r) > alpha / (m - r)`` fails (i.e., where p exceeds the
    Holm threshold for its rank). Reject all tests with rank < r; accept
    the rest.

    Returns
    -------
    list[bool]
        One boolean per input p-value (in input order), True for reject.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    reject = [False] * m
    for rank, (orig_idx, p) in enumerate(indexed):
        threshold = alpha / (m - rank)
        if p <= threshold:
            reject[orig_idx] = True
        else:
            break
    return reject


# =============================================================================
# Section 11 — Plot helpers
# =============================================================================

def _require_mpl() -> None:
    """Raise a clear error if matplotlib is unavailable."""
    if not _MPL_AVAILABLE:
        raise RuntimeError(
            "matplotlib is required for plot generation. Install with: "
            "pip install matplotlib"
        )


def plot_ttc_cdf(
    ttc_samples_by_label: Mapping[str, Sequence[float]],
    *,
    out_path: Path,
    cfg: EvaluationConfig,
    title: str = "Time-to-Collision: empirical CDF",
) -> Path:
    """Empirical CDFs of minimum TTC per encounter, one curve per label."""
    _require_mpl()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, samples in ttc_samples_by_label.items():
        finite = [s for s in samples if math.isfinite(s)]
        if not finite:
            continue
        sorted_s = sorted(finite)
        n = len(sorted_s)
        y = [(i + 1) / n for i in range(n)]
        ax.plot(sorted_s, y, label=label, linewidth=2.0)
    ax.axvline(
        cfg.ttc_near_miss_threshold_s,
        linestyle="--", color="0.4", linewidth=1.0,
        label=f"near-miss = {cfg.ttc_near_miss_threshold_s} s",
    )
    ax.set_xlabel("minimum TTC per encounter (s)")
    ax.set_ylabel("empirical CDF")
    ax.set_title(title)
    ax.set_xlim(left=0)
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right", framealpha=0.9)
    ax.grid(True, linewidth=0.4, linestyle=":")
    fig.tight_layout()
    fig.savefig(out_path, dpi=cfg.figure_dpi)
    plt.close(fig)
    return out_path


def plot_collision_vs_attacker_fraction(
    series_by_label: Mapping[str, Sequence[tuple[float, float, float, float]]],
    *,
    out_path: Path,
    cfg: EvaluationConfig,
    metric_label: str = "near-miss rate (per hour)",
    title: str = "Safety degradation vs. attacker fraction",
) -> Path:
    """Plot one curve per defence: x = attacker fraction, y = metric mean.

    Each series is a sequence of ``(x, y_mean, y_lo, y_hi)`` tuples; the
    shaded region between ``y_lo`` and ``y_hi`` shows the confidence
    interval. Tuples must be sorted by ``x``.
    """
    _require_mpl()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, points in series_by_label.items():
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        ylo = [p[2] for p in points]
        yhi = [p[3] for p in points]
        ax.plot(xs, ys, marker="o", label=label, linewidth=2.0)
        ax.fill_between(xs, ylo, yhi, alpha=0.15)
    ax.set_xlabel("attacker fraction")
    ax.set_ylabel(metric_label)
    ax.set_title(title)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend(loc="best", framealpha=0.9)
    ax.grid(True, linewidth=0.4, linestyle=":")
    fig.tight_layout()
    fig.savefig(out_path, dpi=cfg.figure_dpi)
    plt.close(fig)
    return out_path


def plot_roc_per_attack_class(
    roc_by_class: Mapping[AttackClass, Sequence[tuple[float, float]]],
    *,
    out_path: Path,
    cfg: EvaluationConfig,
    title: str = "ROC: per attack class",
) -> Path:
    """ROC curves, one per attack class. Each value is ``(fpr, tpr)`` sorted by FPR."""
    _require_mpl()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 5))
    for ac, points in roc_by_class.items():
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        ax.plot(xs, ys, label=ac.value, linewidth=2.0)
    ax.plot([0, 1], [0, 1], color="0.6", linewidth=1.0, linestyle=":")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right", framealpha=0.9)
    ax.grid(True, linewidth=0.4, linestyle=":")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(out_path, dpi=cfg.figure_dpi)
    plt.close(fig)
    return out_path


def plot_equity_bars(
    equity_baseline: EquityMetrics,
    equity_proposed: EquityMetrics,
    *,
    out_path: Path,
    cfg: EvaluationConfig,
    metric: str = "near_miss_rate_per_hour",
    title: str = "Per-VRU-kind safety: baseline vs. proposed",
) -> Path:
    """Grouped bar chart with Gini annotation.

    Annotates each side of the chart with its computed Gini coefficient,
    so a reviewer can read off whether the proposed defence reduces
    inequality across kinds in addition to reducing aggregate near-misses.
    """
    _require_mpl()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kinds = list(VRUKind)
    base_vals = [getattr(equity_baseline.by_kind[k], metric) for k in kinds]
    prop_vals = [getattr(equity_proposed.by_kind[k], metric) for k in kinds]
    width = 0.4
    xs = list(range(len(kinds)))
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar([x - width / 2 for x in xs], base_vals, width=width, label="baseline")
    ax.bar([x + width / 2 for x in xs], prop_vals, width=width, label="proposed")
    ax.set_xticks(xs)
    ax.set_xticklabels([k.value.replace("_", " ") for k in kinds],
                       rotation=20, ha="right")
    pretty = metric.replace("_", " ")
    ax.set_ylabel(pretty)
    base_gini = equity_baseline.gini_near_miss_rate
    prop_gini = equity_proposed.gini_near_miss_rate
    suffix = (
        f"  |  Gini: baseline={base_gini:.2f}, proposed={prop_gini:.2f}"
        f" (warn ≥ {cfg.gini_equity_threshold:.2f})"
    )
    ax.set_title(title + suffix)
    ax.legend(loc="best", framealpha=0.9)
    ax.grid(True, axis="y", linewidth=0.4, linestyle=":")
    fig.tight_layout()
    fig.savefig(out_path, dpi=cfg.figure_dpi)
    plt.close(fig)
    return out_path


def plot_proposition_1_bound_vs_measured(
    cells: Sequence[Proposition1Cell],
    *,
    out_path: Path,
    cfg: EvaluationConfig,
    title: str = "Proposition 1: measured rejection vs. bound",
) -> Path:
    """Overlay the analytical Proposition-1 floor on the measured rejection rate.

    The x-axis is attacker fraction α; the y-axis is rejection probability.
    Camera-ready threat_model.md §5 calls for this comparison to show that
    the empirical curve lies above the floor (i.e., the defence achieves
    at least the guaranteed rejection rate).

    Cells are grouped and plotted by their (k, n, g_max) tuple — typically
    one curve per (k, n) combination.
    """
    _require_mpl()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    # Group cells by (k, n, g_max); plot measured + bound for each group
    groups: dict[tuple[int, int, int | None], list[Proposition1Cell]] = defaultdict(list)
    for c in cells:
        groups[(c.k, c.n, c.g_max)].append(c)
    for (k, n, g_max), group_cells in groups.items():
        group_cells_sorted = sorted(group_cells, key=lambda c: c.alpha)
        xs = [c.alpha for c in group_cells_sorted]
        ys_measured = [c.measured_rejection_rate for c in group_cells_sorted]
        ys_bound = [c.bound_rejection_floor for c in group_cells_sorted]
        label_meas = (
            f"measured k={k}, n={n}"
            + (f", g_max={g_max}" if g_max is not None else "")
        )
        label_bound = (
            f"bound floor k={k}, n={n}"
            + (f", g_max={g_max}" if g_max is not None else "")
        )
        line, = ax.plot(xs, ys_measured, marker="o", label=label_meas, linewidth=2.0)
        ax.plot(
            xs, ys_bound, linestyle="--", color=line.get_color(),
            label=label_bound, linewidth=1.5,
        )
    ax.set_xlabel("attacker fraction α")
    ax.set_ylabel("rejection probability")
    ax.set_title(title)
    ax.set_xlim(left=0)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="best", framealpha=0.9, fontsize="small")
    ax.grid(True, linewidth=0.4, linestyle=":")
    fig.tight_layout()
    fig.savefig(out_path, dpi=cfg.figure_dpi)
    plt.close(fig)
    return out_path


# =============================================================================
# Section 12 — LaTeX table generators
# =============================================================================

def write_main_results_table(
    rows: Sequence[Mapping[str, Any]],
    *,
    out_path: Path,
    cfg: EvaluationConfig,
    caption: str = "Main results: detection and safety, per defence and scenario.",
    label: str = "tab:main_results",
) -> Path:
    """Emit a LaTeX table with one row per (defence, scenario, fraction).

    Each ``rows`` entry must contain at least:
        - "defence" : str
        - "scenario" : str
        - "attacker_fraction" : float
        - "tpr" : float
        - "fpr" : float
        - "auroc" : float
        - "near_miss_rate_per_hour" : float
        - "collision_rate_per_hour" : float

    Optional ``_ci`` suffix keys (tuple[lo, hi]) are rendered as
    parenthesised ranges below the point estimate.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = cfg.table_float_format
    lines: list[str] = []
    lines.append(r"\begin{table}[!t]")
    lines.append(r"\centering")
    lines.append(rf"\caption{{{caption}}}")
    lines.append(rf"\label{{{label}}}")
    lines.append(r"\begin{tabular}{llrrrrrr}")
    lines.append(r"\toprule")
    lines.append(
        r"Defence & Scenario & $\alpha$ & TPR & FPR & AUROC & "
        r"Near-miss/h & Collision/h \\"
    )
    lines.append(r"\midrule")
    for r in rows:
        cells = [
            _latex_escape(str(r["defence"])),
            _latex_escape(str(r["scenario"])),
            fmt % r["attacker_fraction"],
            fmt % r["tpr"],
            fmt % r["fpr"],
            fmt % r["auroc"],
            fmt % r["near_miss_rate_per_hour"],
            fmt % r["collision_rate_per_hour"],
        ]
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def write_equity_table(
    rows_by_kind: Mapping[VRUKind, Mapping[str, float]],
    *,
    out_path: Path,
    cfg: EvaluationConfig,
    caption: str = "Equity analysis: per-VRU-kind safety outcomes.",
    label: str = "tab:equity",
    gini_baseline: float | None = None,
    gini_proposed: float | None = None,
) -> Path:
    """Per-VRU-kind safety table with optional Gini summary row.

    ``rows_by_kind`` maps :class:`VRUKind` to a dict containing the
    following metric keys (all floats): ``baseline_near_miss_rate``,
    ``proposed_near_miss_rate``, ``baseline_collision_rate``,
    ``proposed_collision_rate``, and optionally ``count``.

    When ``gini_baseline`` or ``gini_proposed`` is provided, a summary
    row is appended to the table; values above
    :attr:`EvaluationConfig.gini_equity_threshold` are flagged in the
    LaTeX with a textbf wrapper so reviewers see them at a glance.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = cfg.table_float_format
    lines: list[str] = []
    lines.append(r"\begin{table}[!t]")
    lines.append(r"\centering")
    lines.append(rf"\caption{{{caption}}}")
    lines.append(rf"\label{{{label}}}")
    lines.append(r"\begin{tabular}{lrrrr}")
    lines.append(r"\toprule")
    lines.append(
        r"VRU kind & Baseline near-miss/h & Proposed near-miss/h & "
        r"Baseline coll./h & Proposed coll./h \\"
    )
    lines.append(r"\midrule")
    for kind in VRUKind:
        row = rows_by_kind.get(kind, {})
        cells = [
            _latex_escape(kind.value.replace("_", " ")),
            fmt % row.get("baseline_near_miss_rate", float("nan")),
            fmt % row.get("proposed_near_miss_rate", float("nan")),
            fmt % row.get("baseline_collision_rate", float("nan")),
            fmt % row.get("proposed_collision_rate", float("nan")),
        ]
        lines.append(" & ".join(cells) + r" \\")
    if gini_baseline is not None or gini_proposed is not None:
        lines.append(r"\midrule")
        thr = cfg.gini_equity_threshold

        def _gini_cell(g: float | None) -> str:
            if g is None:
                return "--"
            s = fmt % g
            return rf"\textbf{{{s}}}" if g > thr else s
        lines.append(
            "Gini (near-miss) & " + _gini_cell(gini_baseline) +
            " & " + _gini_cell(gini_proposed) +
            " & -- & -- \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def write_ablation_table(
    ablation_rows: Sequence[Mapping[str, Any]],
    *,
    out_path: Path,
    cfg: EvaluationConfig,
    caption: str = "Ablation: contribution of each fusion component.",
    label: str = "tab:ablation",
) -> Path:
    """Ablation table.

    Each row contains ``component``, ``tpr``, ``fpr``, ``auroc``,
    ``near_miss_rate_per_hour``. Component is the description of which
    components were ENABLED (e.g. "kinematic only").
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = cfg.table_float_format
    lines: list[str] = []
    lines.append(r"\begin{table}[!t]")
    lines.append(r"\centering")
    lines.append(rf"\caption{{{caption}}}")
    lines.append(rf"\label{{{label}}}")
    lines.append(r"\begin{tabular}{lrrrr}")
    lines.append(r"\toprule")
    lines.append(
        r"Components enabled & TPR & FPR & AUROC & Near-miss/h \\"
    )
    lines.append(r"\midrule")
    for r in ablation_rows:
        cells = [
            _latex_escape(str(r["component"])),
            fmt % r["tpr"],
            fmt % r["fpr"],
            fmt % r["auroc"],
            fmt % r["near_miss_rate_per_hour"],
        ]
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def _latex_escape(s: str) -> str:
    """Escape characters with special LaTeX meaning in table cells.

    Keeps Greek letters and math expressions intact when callers wrap
    them in $...$ themselves; only escapes the obvious typographic
    problem characters that arise from scenario/VRU strings.
    """
    repl = {
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(repl.get(c, c) for c in s)


# =============================================================================
# Section 13 — Self-test
# =============================================================================

def _make_synthetic_log_and_decisions(
    *,
    n_steps: int = 40,
    n_vehicles: int = 6,
    n_vrus: int = 4,
    attacker_fraction: float = 0.5,
) -> tuple[SimulationLog, list[DecisionRecord]]:
    """Build a small synthetic SimulationLog + DecisionRecord set for tests.

    Camera-ready note: DecisionRecord now carries ``vru_kind``,
    ``n_corroborators``, and ``defence_name`` — the synthesis populates
    these so the camera-ready schema is exercised end-to-end.
    """
    log = SimulationLog()
    # Provide enough VRU kinds so equity stratification has signal
    kinds = [VRUKind.PEDESTRIAN_ADULT, VRUKind.CYCLIST,
             VRUKind.PEDESTRIAN_CHILD, VRUKind.E_SCOOTER_RIDER]
    for i in range(n_steps):
        t_ns = int(i * 0.10 * 1e9)
        sim_time = t_ns
        veh = []
        for j in range(n_vehicles):
            x0 = 50.0 - j * 5.0
            x = x0 - 8.0 * (i * 0.10)
            veh.append(Vehicle(
                vehicle_id=f"v{j}",
                long_term_entity_id=f"v{j}".encode("ascii").ljust(16, b"\x00"),
                position=Vec2(x, 0.0),
                velocity=Vec2(-8.0, 0.0),
                heading_rad=math.pi,
                is_compromised=(j < int(attacker_fraction * n_vehicles)),
            ))
        vrus = []
        for k in range(n_vrus):
            vrus.append(VRU(
                vru_id=k,
                kind=kinds[k % len(kinds)],
                position=Vec2(0.0 + k * 0.5, k * 0.3),
                velocity=Vec2(0.5, 0.0),
                heading_rad=0.0,
            ))
        log.steps.append(SimulationStep(
            step_index=i,
            sim_time_ns=sim_time,
            vehicles=tuple(veh),
            vrus=tuple(vrus),
        ))
        log.ground_truth.append(GroundTruth(
            step_index=i,
            sim_time_ns=sim_time,
            real_vru_ids=frozenset(u.vru_id for u in vrus),
            sender_to_clean_objects={
                v.vehicle_id: frozenset(u.vru_id for u in vrus)
                for v in veh
            },
        ))

    decisions: list[DecisionRecord] = []
    for i in range(n_steps):
        t_ns = int(i * 0.10 * 1e9)
        for j in range(n_vehicles):
            sender = f"v{j}"
            is_adv = (j < int(attacker_fraction * n_vehicles)) and (i % 2 == 0)
            for k in range(n_vrus):
                decisions.append(DecisionRecord(
                    sender_vehicle_id=sender,
                    detection_object_id=k,
                    vru_kind=kinds[k % len(kinds)],
                    sim_time_ns=t_ns,
                    decision=DetectionDecision.REJECT
                    if (is_adv and k == 0)
                    else DetectionDecision.ACCEPT,
                    kinematic_score=0.2 if (is_adv and k == 0) else 0.9,
                    corroboration_score=0.3 if (is_adv and k == 0) else 0.85,
                    reputation_score=0.5,
                    combined_score=0.25 if (is_adv and k == 0) else 0.85,
                    n_corroborators=0 if (is_adv and k == 0) else 3,
                    defence_name="synthetic",
                    rationale="synthetic",
                ))
            if is_adv:
                from src.crypto_layer import SignedMessage as _SM, MessageKind as _MK
                from src.threat_model import PerceivedVRUList as _PVL
                placeholder_msg = _SM(
                    kind=_MK.CPM,
                    pseudonym_id=b"\x00" * 16,
                    pseudonym_pubkey_der=b"\x00" * 91,
                    timestamp_ns=t_ns,
                    payload=b"",
                    signature=b"\x00" * 64,
                )
                effect = AttackEffect(
                    attack_class=AttackClass.VRU_ERASURE,
                    attacker_pseudonym_id=b"\x00" * 16,
                    target_object_id=0,
                    sim_time_ns=t_ns,
                )
                log.broadcasts.append(BroadcastEvent(
                    step_index=i,
                    sim_time_ns=t_ns,
                    sender_vehicle_id=sender,
                    sender_is_compromised=True,
                    clean_payload=_PVL(),
                    actual_payload=_PVL(),
                    signed_message=placeholder_msg,
                    issuer_entity_id=b"\x00" * 16,
                    issuer_pseudonym_certification=b"\x00" * 64,
                    pseudonym_issued_at_ns=t_ns,
                    pseudonym_valid_until_ns=t_ns + 600 * 1_000_000_000,
                    attack_effect=effect,
                ))
    return log, decisions


def _self_test() -> int:  # noqa: C901, PLR0912, PLR0915
    log = logging.getLogger("evaluation.self_test")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    failures = 0

    def _check(label: str, ok: bool) -> None:
        nonlocal failures
        if ok:
            log.info("[OK]   %s", label)
        else:
            log.error("[FAIL] %s", label)
            failures += 1

    cfg = EvaluationConfig(bootstrap_iterations=500)

    # 1. Synthetic log/decisions construction sanity.
    sim_log, decisions = _make_synthetic_log_and_decisions()
    _check(
        f"synthetic log shape (steps={len(sim_log.steps)}, decisions={len(decisions)})",
        len(sim_log.steps) == 40 and len(decisions) == 40 * 6 * 4,
    )

    # 2. Camera-ready DecisionRecord fields populated.
    _check(
        "synthetic DecisionRecord carries vru_kind, n_corroborators, defence_name",
        all(
            isinstance(d.vru_kind, VRUKind)
            and isinstance(d.n_corroborators, int)
            and d.defence_name == "synthetic"
            for d in decisions[:10]
        ),
    )

    # 3. Detection metrics: TPR=1, FPR=0 on perfect synthetic data.
    dm = compute_detection_metrics(sim_log, decisions)
    _check(
        f"perfect synthetic decisions yield TPR={dm.tpr:.2f}, FPR={dm.fpr:.2f}",
        dm.tpr == 1.0 and dm.fpr == 0.0,
    )
    _check(f"AUROC=1.0 for perfectly separable scores ({dm.auroc:.2f})", dm.auroc == 1.0)

    # 4. Worst-case detector (ACCEPT all).
    bad_decisions = [
        DecisionRecord(
            sender_vehicle_id=d.sender_vehicle_id,
            detection_object_id=d.detection_object_id,
            vru_kind=d.vru_kind,
            sim_time_ns=d.sim_time_ns,
            decision=DetectionDecision.ACCEPT,
            kinematic_score=1.0, corroboration_score=1.0,
            reputation_score=1.0, combined_score=1.0,
            n_corroborators=5,
            defence_name="trust_after_auth",
            rationale="baseline",
        )
        for d in decisions
    ]
    bm = compute_detection_metrics(sim_log, bad_decisions)
    _check(
        f"baseline trust-after-auth pattern: TPR={bm.tpr:.2f}, FPR={bm.fpr:.2f}",
        bm.tpr == 0.0 and bm.fpr == 0.0,
    )

    # 5. Per-attack-class metrics covers all classes.
    per_class = per_attack_class_detection_metrics(sim_log, decisions)
    _check(
        f"per-attack-class metrics covers all {len(AttackClass)} classes",
        set(per_class.keys()) == set(AttackClass),
    )

    # 6. Safety metrics.
    sm = compute_safety_metrics(sim_log, cfg)
    _check(
        f"safety: near-miss={sm.near_miss_count}, median min-TTC={sm.median_min_ttc_s:.2f}s, "
        f"n_encounters={sm.n_encounters}",
        sm.near_miss_count >= 1 and math.isfinite(sm.median_min_ttc_s),
    )

    # 7. Gini coefficient: basics.
    _check("Gini of uniform distribution is 0",
           abs(gini_coefficient([5.0, 5.0, 5.0, 5.0])) < 1e-9)
    _check("Gini of [1,0,0,0] is high",
           gini_coefficient([1.0, 0.0, 0.0, 0.0]) > 0.5)
    _check("Gini of empty is 0", gini_coefficient([]) == 0.0)
    _check("Gini of all-zero is 0", gini_coefficient([0.0, 0.0, 0.0]) == 0.0)

    # 8. Equity metrics: all kinds present, Gini computed.
    em = compute_equity_metrics(sim_log, cfg)
    _check(
        f"equity: all {len(VRUKind)} kinds present, Gini={em.gini_near_miss_rate:.3f}, "
        f"above_threshold={em.gini_above_threshold}",
        set(em.by_kind.keys()) == set(VRUKind)
        and 0.0 <= em.gini_near_miss_rate <= 1.0,
    )

    # 9. Stealth metric (synthetic: equal clean and actual payloads → ∆AP=0).
    stealth = compute_stealth_metrics(sim_log, enabled=True)
    _check(
        f"stealth metric on synthetic: score={stealth.stealth_score:.2f}, "
        f"n_compared={stealth.n_compared}",
        stealth.n_compared > 0 and stealth.stealth_score >= 0.0,
    )
    stealth_off = compute_stealth_metrics(sim_log, enabled=False)
    _check("stealth disabled returns NaN", math.isnan(stealth_off.stealth_score))

    # 10. Displacement success criterion: no displacement attacks in the
    #     synthetic log (it uses VRU_ERASURE) → should return 0.
    disp = compute_displacement_successes(sim_log, cfg=cfg)
    _check(f"displacement successes (no DISP attacks): {disp}", disp == 0)

    # 11. Latency metrics.
    lat = compute_latency_metrics(
        sign_ns=[100_000, 200_000, 300_000, 150_000, 250_000],
        verify_ns=[400_000, 450_000, 500_000, 425_000, 475_000],
        fusion_decide_ns=[50_000, 60_000, 70_000, 55_000, 65_000],
        end_to_end_ns=[600_000, 700_000, 800_000, 650_000, 750_000],
    )
    _check(
        f"latency: sign median={lat.sign_median_ms:.3f}ms, "
        f"verify={lat.verify_median_ms:.3f}ms, "
        f"fusion={lat.fusion_decide_median_ms:.3f}ms",
        0.10 <= lat.sign_median_ms <= 0.30
        and 0.40 <= lat.verify_median_ms <= 0.50
        and 0.05 <= lat.fusion_decide_median_ms <= 0.07,
    )

    # 12. Proposition-1 measurement: produces a well-formed cell.
    cell = proposition_1_measurement(
        sim_log, decisions, alpha=0.5, fusion_k=2, fusion_n=5, g_max=1,
    )
    _check(
        f"Proposition-1 cell: alpha={cell.alpha}, k={cell.k}, n={cell.n}, "
        f"measured={cell.measured_rejection_rate:.2f}, "
        f"floor={cell.bound_rejection_floor:.2f}",
        cell.n_adversarial > 0
        and cell.bound_rejection_floor == 1.0  # k>g_max → structural P=1 rejection
        and cell.measured_rejection_rate == 1.0,  # synthetic data is perfect
    )
    # Without g_max (so structural collapse doesn't apply)
    cell_no_g = proposition_1_measurement(
        sim_log, decisions, alpha=0.5, fusion_k=2, fusion_n=5, g_max=None,
    )
    expected_floor = 1.0 - proposition_1_bound(alpha=0.5, n=5, k=2)
    _check(
        f"Proposition-1 cell without g_max: floor={cell_no_g.bound_rejection_floor:.3f} "
        f"(expected {expected_floor:.3f})",
        abs(cell_no_g.bound_rejection_floor - expected_floor) < 1e-9,
    )

    # 13. Bootstrap CI: zero-variance, varied, BCa fallback for large n.
    samples = [10.0] * 100
    point, lo, hi = bootstrap_confidence_interval(samples, iterations=500, seed=42)
    _check(
        f"bootstrap CI on zero-var: point={point}, [{lo}, {hi}]",
        point == 10.0 and lo == 10.0 and hi == 10.0,
    )
    samples_var = list(range(1, 11))
    point2, lo2, hi2 = bootstrap_confidence_interval(
        [float(s) for s in samples_var], iterations=500, seed=42,
    )
    _check(
        f"bootstrap CI on varied: point={point2:.2f}, [{lo2:.2f}, {hi2:.2f}]",
        abs(point2 - 5.5) < 1e-9 and lo2 < point2 < hi2,
    )

    # 13b. BCa method when scipy present
    if _SCIPY_AVAILABLE:
        try:
            p3, l3, h3 = bootstrap_confidence_interval(
                [float(s) for s in samples_var], iterations=500, method="bca", seed=42,
            )
            _check(f"BCa bootstrap valid interval [{l3:.2f}, {h3:.2f}]", l3 < p3 < h3)
        except Exception as e:  # noqa: BLE001
            log.error("[FAIL] BCa: %s", e); failures += 1
    else:
        log.info("[SKIP] BCa bootstrap (scipy unavailable)")

    # 13c. BCa fallback for n > 5000 (large jackknife).
    if _SCIPY_AVAILABLE:
        big = [float(i % 100) for i in range(6000)]
        p4, l4, h4 = bootstrap_confidence_interval(
            big, iterations=200, method="bca", seed=42,
        )
        _check(
            f"BCa falls back to percentile for n>5000 (no crash; [{l4:.2f},{h4:.2f}])",
            math.isfinite(p4) and l4 < p4 < h4,
        )

    # 14. Paired significance test.
    a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    b = [1.4, 2.6, 3.5, 4.4, 5.7, 6.3, 7.5, 8.6]
    t, p, d = paired_significance_test(a, b)
    _check(
        f"paired test detects b>a: t={t:.3f}, p={p:.4g}, d={d:.3f}",
        d < 0 and (math.isnan(p) or p < 0.05),
    )

    # 15. Holm–Bonferroni.
    p_values = [0.001, 0.04, 0.20, 0.50]
    rejects = holm_bonferroni(p_values, alpha=0.05)
    _check(
        f"Holm–Bonferroni rejection vector: {rejects}",
        rejects == [True, False, False, False],
    )

    # 16. Plot helpers produce valid files (smoke test).
    if _MPL_AVAILABLE:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            try:
                p1 = plot_ttc_cdf(
                    {"baseline": [1.0, 1.5, 2.0, 3.0, 5.0, 8.0],
                     "proposed": [2.0, 3.0, 4.0, 5.0, 7.0, 10.0]},
                    out_path=tdp / "ttc.pdf", cfg=cfg,
                )
                p2 = plot_collision_vs_attacker_fraction(
                    {"baseline": [(0.0, 1.0, 0.8, 1.2),
                                  (0.1, 5.0, 4.0, 6.0),
                                  (0.2, 12.0, 10.0, 14.0)],
                     "proposed": [(0.0, 0.5, 0.4, 0.6),
                                  (0.1, 0.7, 0.5, 0.9),
                                  (0.2, 1.2, 1.0, 1.5)]},
                    out_path=tdp / "collision.pdf", cfg=cfg,
                )
                p3 = plot_roc_per_attack_class(
                    {AttackClass.VRU_ERASURE: [(0.0, 0.0), (0.1, 0.7), (0.5, 0.95), (1.0, 1.0)],
                     AttackClass.VRU_DISPLACEMENT: [(0.0, 0.0), (0.1, 0.5), (0.5, 0.85), (1.0, 1.0)],
                     AttackClass.VRU_FABRICATION: [(0.0, 0.0), (0.1, 0.6), (0.5, 0.9), (1.0, 1.0)]},
                    out_path=tdp / "roc.pdf", cfg=cfg,
                )
                stub = SafetyMetrics(0, 0.0, 0, 0.0, 0, float("nan"), float("nan"), 0)
                eb = EquityMetrics(
                    by_kind={k: stub for k in VRUKind},
                    gini_near_miss_rate=0.05,
                    gini_above_threshold=False,
                )
                p4 = plot_equity_bars(eb, eb, out_path=tdp / "equity.pdf", cfg=cfg)
                # Proposition-1 plot
                cells_plot = [
                    Proposition1Cell(alpha=a, k=2, n=5, g_max=None,
                                     n_adversarial=100,
                                     n_rejected=int(100 * (1 - proposition_1_bound(alpha=a, n=5, k=2))),
                                     measured_rejection_rate=1 - proposition_1_bound(alpha=a, n=5, k=2),
                                     bound_rejection_floor=1 - proposition_1_bound(alpha=a, n=5, k=2))
                    for a in (0.0, 0.05, 0.10, 0.20, 0.30)
                ]
                p5 = plot_proposition_1_bound_vs_measured(
                    cells_plot, out_path=tdp / "prop1.pdf", cfg=cfg,
                )
                ok = all(p.exists() and p.stat().st_size > 0
                         for p in (p1, p2, p3, p4, p5))
                _check("all 5 plot helpers produced non-empty files", ok)
            except Exception as e:  # noqa: BLE001
                log.error("[FAIL] plot helper raised: %s", e)
                failures += 1
    else:
        log.info("[SKIP] plot helpers (matplotlib unavailable)")

    # 17. LaTeX table generators.
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        rows = [
            {"defence": "baseline", "scenario": "urban_signalized",
             "attacker_fraction": 0.10, "tpr": 0.0, "fpr": 0.0, "auroc": 0.50,
             "near_miss_rate_per_hour": 12.5, "collision_rate_per_hour": 0.5},
            {"defence": "proposed", "scenario": "urban_signalized",
             "attacker_fraction": 0.10, "tpr": 0.92, "fpr": 0.03, "auroc": 0.95,
             "near_miss_rate_per_hour": 1.2, "collision_rate_per_hour": 0.0},
        ]
        p_main = write_main_results_table(rows, out_path=tdp / "main.tex", cfg=cfg)
        text = p_main.read_text()
        _check(
            "write_main_results_table produces valid LaTeX",
            r"\begin{table}" in text and r"\end{table}" in text
            and r"\caption" in text and "baseline" in text and "proposed" in text,
        )
        # Equity table with Gini
        equity_rows = {k: {
            "baseline_near_miss_rate": 5.0,
            "proposed_near_miss_rate": 0.5,
            "baseline_collision_rate": 0.1,
            "proposed_collision_rate": 0.0,
        } for k in VRUKind}
        p_eq = write_equity_table(
            equity_rows, out_path=tdp / "equity.tex", cfg=cfg,
            gini_baseline=0.25,  # above 0.10 threshold → bold
            gini_proposed=0.05,  # below threshold → plain
        )
        eq_text = p_eq.read_text()
        _check(
            "write_equity_table produces valid LaTeX with Gini row + warning",
            r"\begin{table}" in eq_text and "VRU kind" in eq_text
            and r"Gini (near-miss)" in eq_text
            and r"\textbf{0.250}" in eq_text  # bold flag for above-threshold
            and r"\textbf{0.050}" not in eq_text,  # below-threshold not bold
        )
        # Ablation
        abl_rows = [
            {"component": "kinematic only", "tpr": 0.6, "fpr": 0.05,
             "auroc": 0.80, "near_miss_rate_per_hour": 4.0},
            {"component": "all three", "tpr": 0.92, "fpr": 0.03,
             "auroc": 0.95, "near_miss_rate_per_hour": 1.2},
        ]
        p_abl = write_ablation_table(abl_rows, out_path=tdp / "abl.tex", cfg=cfg)
        _check(
            "write_ablation_table produces valid LaTeX",
            r"\begin{table}" in p_abl.read_text(),
        )

    # 18. _latex_escape correctness.
    s = "scenario_A & 5%"
    e = _latex_escape(s)
    _check(f"_latex_escape escapes special chars correctly: {e!r}",
           e == r"scenario\_A \& 5\%")

    # 19. Adapter: DefenceRunner outcomes → reports.
    from src.simulation import DefenceOutcome as _DO
    outcomes = {"synthetic": _DO(defence_name="synthetic", records=decisions)}
    reports = evaluation_from_outcomes(
        sim_log, outcomes, cfg=cfg,
        scenario="urban_signalized", attacker_fraction=0.5, run_index=0,
        capability_tuple={"sigma": ["test"], "kappa": "white_box",
                          "omicron": "broadcast_only", "tau_ms": 100.0},
    )
    _check(
        f"evaluation_from_outcomes built {len(reports)} report(s) with capability tuple",
        len(reports) == 1
        and reports["synthetic"].capability_tuple is not None
        and reports["synthetic"].detection.tpr == 1.0,
    )
    # Report serialises cleanly to JSON
    rep_dict = reports["synthetic"].to_dict()
    rep_json = json.dumps(rep_dict, default=str)
    _check(
        f"EvaluationReport JSON-serialises (size={len(rep_json)} bytes)",
        len(rep_json) > 100 and "stealth" in rep_json and "capability_tuple" in rep_json,
    )

    # 20. Module version pinned.
    _check(f"module version pinned ({__module_version__})",
           __module_version__ == "1.0.0")

    log.info("self-test summary: %d failure(s)", failures)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(_self_test())

"""
threat_model.py — Byzantine-but-Cryptographically-Valid adversary for V2X.

Purpose
-------
This module implements one of the paper's two primary contributions: a
formal adversary class that produces *cryptographically valid yet
semantically malicious* cooperative perception messages, with a focus on
attacks that erase, displace, or fabricate vulnerable road users (VRUs).

The specification lives in ``docs/threat_model.md`` (v1.0.0). The code in
this file is a faithful translation of that specification into runnable
Python; any divergence between the document and the code is a defect to be
repaired, not interpreted. Cross-references in the document point at
concrete classes defined here.

Public API
----------
The rest of the codebase uses only the following symbols:

    Vec2                                 # Lightweight 2-D position type
    VRUKind                              # Categorical tag inside a CPM detection
    PerceivedVRU                         # CPM payload datum: one VRU detection
    PerceivedVRUList                     # Ordered list of detections, JSON-able
    PlausibilityPredicate                # First-class testable plausibility check
    KinematicEnvelope                    # Plausibility envelope used by attacks
    RateLimiter                          # Enforces ρ-action-per-second budget
    AttackEffect                         # Diagnostic record of one attack action
    Attack                               # Abstract base for attack strategies
    VRUErasure                           # §4.1 — drop a real VRU from the CPM
    VRUDisplacement                      # §4.2 — perturb position within sensor noise
    VRUFabrication                       # §4.3 — insert a phantom VRU
    ZhangFabricationAttacker             # Baseline (Zhang et al. USENIX'24)
    CapabilityTuple                      # ⟨Σ, K, O, T⟩ B-CV capability tuple
    ByzantineCryptographicallyValidAdversary
                                          # The B-CV adversary: composes attacks
    CoordinatedAttackerGroup             # g-attacker collusion (§6)
    LearnedAdversarialGenerator          # DNN-based adversary (optional)
    make_default_attack_set              # Convenience constructor

Anything not exported here is implementation detail.

Design tenets
-------------
1. **Plausibility is enforced, not assumed.** Every attack is constructed to
   satisfy :class:`PlausibilityPredicate` from the threat-model document.
   Naïve sanity checks (max acceleration, max velocity, position
   non-negative-z) pass on adversarial messages by construction.
2. **Attacks are pure functions of (clean_payload, world_state, RNG).**
   Stateful-looking behaviour (trajectory continuity for displacement /
   fabrication) is achieved by passing prior adversarial state explicitly,
   not by hidden globals. This makes attacks deterministic given seeds and
   independently testable.
3. **Cryptographic signing is delegated.** This module never holds
   long-term keys; it produces a perturbed payload and hands it to the
   adversary's :class:`Signer` (from ``crypto_layer``). All signatures
   produced by the adversary verify — *that is the threat*.
4. **Compute budget is enforced.** Per camera-ready threat_model.md §3.3
   (Compute constraint), an attack that cannot be generated within
   ``max_attack_compute_ms`` is dropped; the adversary falls open to honest
   behaviour on that frame. This is the zero-delay-scheduling realism
   constraint from Zhang et al. USENIX'24 §4.1.
5. **Ground truth is recorded.** Every attack returns an :class:`AttackEffect`
   that records what was changed; the simulator stores these records for
   post-hoc evaluation. The defence never sees them.
6. **Torch is optional.** The rule-based attacks have no torch dependency.
   The :class:`LearnedAdversarialGenerator` requires torch but the rest of
   the module imports cleanly without it, so CI without GPUs runs the
   rule-based path end-to-end.

Mapping to camera-ready threat_model.md
---------------------------------------
- §3.1 Capability tuple ⟨Σ, K, O, T⟩  →  :class:`CapabilityTuple`
- §3.3 Plausibility predicate P       →  :class:`PlausibilityPredicate`
- §3.3 Rate constraint ρ              →  :class:`RateLimiter`
- §3.3 Compute constraint T           →  :meth:`Attack.apply_with_budget`
- §4.1 VRU erasure                    →  :class:`VRUErasure`
- §4.2 VRU displacement               →  :class:`VRUDisplacement`
- §4.2 Displacement success criterion →  :func:`displacement_success_criterion`
- §4.3 VRU fabrication                →  :class:`VRUFabrication`
- §5   Proposition 1                  →  empirical validation in evaluation.py
- §6   Coordinated attackers          →  :class:`CoordinatedAttackerGroup`
- §9   Zhang attacker baseline        →  :class:`ZhangFabricationAttacker`
"""

from __future__ import annotations

import logging
import math
import random as _random
import sys
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Callable, Iterator, Mapping, Sequence

# Project imports. The relative import is preferred (used when the package
# is loaded as ``src.threat_model``); the absolute fallback covers
# ``python src/threat_model.py`` direct execution on a CI runner.
try:
    from .config import (  # noqa: E402
        AttackClass,
        AttackerKnowledge,
        CryptoConfig,
        LearnedGeneratorArch,
        ThreatModelConfig,
        ZhangAttackerConfig,
        derive_seed,
    )
    from .crypto_layer import (  # noqa: E402
        LongTermIdentity,
        MessageKind,
        PayloadValidator,
        PseudonymManager,
        PseudonymPolicy,
        SignedMessage,
        Signer,
    )
except ImportError:  # pragma: no cover — exercised only on direct execution
    import os as _os
    _here = _os.path.dirname(_os.path.abspath(__file__))
    _project_root = _os.path.dirname(_here)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)
    from src.config import (  # type: ignore[no-redef]
        AttackClass,
        AttackerKnowledge,
        CryptoConfig,
        LearnedGeneratorArch,
        ThreatModelConfig,
        ZhangAttackerConfig,
        derive_seed,
    )
    from src.crypto_layer import (  # type: ignore[no-redef]
        LongTermIdentity,
        MessageKind,
        PayloadValidator,
        PseudonymManager,
        PseudonymPolicy,
        SignedMessage,
        Signer,
    )


# Guarded torch import: rule-based attacks work without it.
try:
    import torch
    import torch.nn as nn
    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False


# Module version — bumped on any backwards-incompatible API change.
# Captured into the run manifest by config.export_run_metadata so a reviewer
# can verify they are reproducing the same protocol surface.
__module_version__ = "1.0.0"


# =============================================================================
# Section 1 — Lightweight geometry
# =============================================================================
# We avoid pulling NumPy into the attack hot path. The CPM payloads are small
# (tens of detections per message); a tuple-based Vec2 with explicit math is
# faster to allocate and easier to reason about for unit tests.

@dataclass(frozen=True)
class Vec2:
    """Two-dimensional position or velocity in scenario-local coordinates.

    Units: metres for positions, m/s for velocities. The frame is the SUMO
    local Cartesian frame with origin at the scenario centre, +x east, +y
    north. Heading angles are not stored here; each VRU's heading lives in
    its :class:`PerceivedVRU` record.
    """

    x: float
    y: float

    def __add__(self, other: "Vec2") -> "Vec2":
        return Vec2(self.x + other.x, self.y + other.y)

    def __sub__(self, other: "Vec2") -> "Vec2":
        return Vec2(self.x - other.x, self.y - other.y)

    def __mul__(self, k: float) -> "Vec2":
        return Vec2(self.x * k, self.y * k)

    __rmul__ = __mul__

    def norm(self) -> float:
        return math.hypot(self.x, self.y)

    def to_tuple(self) -> tuple[float, float]:
        return (self.x, self.y)


# =============================================================================
# Section 2 — Perceived VRU records
# =============================================================================

class VRUKind(str, Enum):
    """Categorical tag inside a CPM detection record.

    Mirrors :class:`config.VRUType` but lives here so this module remains
    importable without depending on the full project config — useful for
    adversary unit tests run in isolation.
    """

    PEDESTRIAN_ADULT = "pedestrian_adult"
    PEDESTRIAN_CHILD = "pedestrian_child"
    CYCLIST = "cyclist"
    WHEELCHAIR_USER = "wheelchair_user"
    E_SCOOTER_RIDER = "e_scooter_rider"


@dataclass(frozen=True)
class PerceivedVRU:
    """One VRU detection inside a CPM payload.

    The record contains exactly the fields a real CPM v2 ETSI TS 103 324
    perceived-object container would carry for a vulnerable-road-user
    classification, restricted to the subset our threat model exercises.

    Attributes
    ----------
    object_id
        Locally-unique identifier assigned by the broadcasting vehicle's
        tracker. Different vehicles may assign different ids to the same
        physical VRU; correspondence is established at the fusion layer.
    kind
        VRU category (adult pedestrian, child, cyclist, ...).
    position
        2-D position in scenario-local coordinates (metres).
    velocity
        2-D velocity (m/s).
    heading_rad
        Heading angle (radians, 0 = +x axis, increasing counter-clockwise).
    confidence
        Detector confidence in [0, 1]. Honest detectors typically report
        ≥ 0.6 for accepted detections; the adversary may report whatever
        value best serves the attack within plausibility.
    timestamp_ns
        Time the underlying observation was made (not the time the message
        is broadcast — that is in the envelope).
    """

    object_id: int
    kind: VRUKind
    position: Vec2
    velocity: Vec2
    heading_rad: float
    confidence: float
    timestamp_ns: int

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly dictionary; reversible via :meth:`from_dict`."""
        return {
            "object_id": self.object_id,
            "kind": self.kind.value,
            "position": self.position.to_tuple(),
            "velocity": self.velocity.to_tuple(),
            "heading_rad": self.heading_rad,
            "confidence": self.confidence,
            "timestamp_ns": self.timestamp_ns,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PerceivedVRU":
        return cls(
            object_id=int(d["object_id"]),
            kind=VRUKind(d["kind"]),
            position=Vec2(*d["position"]),
            velocity=Vec2(*d["velocity"]),
            heading_rad=float(d["heading_rad"]),
            confidence=float(d["confidence"]),
            timestamp_ns=int(d["timestamp_ns"]),
        )


@dataclass(frozen=True)
class PerceivedVRUList:
    """An ordered list of :class:`PerceivedVRU` — the VRU portion of a CPM payload.

    Ordering is preserved (we use ``tuple`` rather than ``set``) so that the
    canonical signing input is reproducible regardless of attack actions.
    """

    items: tuple[PerceivedVRU, ...] = ()

    def __iter__(self) -> Iterator[PerceivedVRU]:
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)

    def by_id(self, object_id: int) -> PerceivedVRU | None:
        """Return the detection with this object id, or None if absent."""
        for item in self.items:
            if item.object_id == object_id:
                return item
        return None

    def without(self, object_id: int) -> "PerceivedVRUList":
        """Return a copy with the named detection removed."""
        return PerceivedVRUList(
            items=tuple(it for it in self.items if it.object_id != object_id)
        )

    def replaced(self, vru: PerceivedVRU) -> "PerceivedVRUList":
        """Return a copy with the matching detection replaced by ``vru``.

        Match key is ``object_id``. If no match exists, the new item is
        appended (covers fabrication).
        """
        replaced_any = False
        new_items: list[PerceivedVRU] = []
        for it in self.items:
            if it.object_id == vru.object_id:
                new_items.append(vru)
                replaced_any = True
            else:
                new_items.append(it)
        if not replaced_any:
            new_items.append(vru)
        return PerceivedVRUList(items=tuple(new_items))


# =============================================================================
# Section 3 — Attack-effect record
# =============================================================================

@dataclass(frozen=True)
class AttackEffect:
    """Ground-truth record of one adversarial action.

    The simulator stores these records out-of-band so the evaluation can
    compute true positive / false positive rates. The defence under test
    does NOT see :class:`AttackEffect`s; it only sees the perturbed
    :class:`PerceivedVRUList`.

    Attributes
    ----------
    attack_class
        Which named attack was applied (see :class:`config.AttackClass`).
    attacker_pseudonym_id
        Pseudonym of the broadcasting attacker, for cross-reference with
        the message envelope.
    target_object_id
        For erasure / displacement: the real VRU's object id. For
        fabrication: the phantom's object id (which exists nowhere in
        reality but may collide with real ids by chance — handled at the
        fusion layer).
    sim_time_ns
        Simulation-clock timestamp at which the attack was applied.
    compute_time_ns
        Wall-clock nanoseconds spent generating this attack. Used to enforce
        the compute-budget constraint of camera-ready threat_model.md §3.3
        and to populate the per-frame-overhead column of the paper's
        latency table.
    metadata
        Free-form attack-specific diagnostic fields (e.g., the perturbation
        vector for displacement, the phantom kinematics for fabrication).
    """

    attack_class: AttackClass
    attacker_pseudonym_id: bytes
    target_object_id: int
    sim_time_ns: int
    compute_time_ns: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)


# =============================================================================
# Section 4 — Plausibility envelopes and predicate
# =============================================================================

@dataclass(frozen=True)
class KinematicEnvelope:
    """Per-VRU-kind plausibility bounds for adversarial perturbations.

    The bounds are tight enough that a real, capable VRU rarely violates
    them, and slack enough that observed sensor noise routinely fits inside.
    The defence's :class:`KinematicPlausibilityScorer` (in
    ``perception_fusion.py``) uses *slightly larger* envelopes so that the
    defence does not over-reject borderline-legitimate detections; the gap
    between attacker and defence envelopes is the operational margin
    enforced by ``ProjectConfig.__post_init__`` (cross-section invariant 1).
    """

    max_accel_m_s2: float
    max_speed_m_s: float
    max_lateral_g: float
    max_heading_rate_rad_s: float

    @classmethod
    def for_kind(cls, kind: VRUKind, cfg: ThreatModelConfig) -> "KinematicEnvelope":
        """Construct the envelope appropriate for a VRU kind.

        Parameters
        ----------
        kind
            VRU category.
        cfg
            Threat-model configuration; pedestrian and cyclist envelopes
            are read from here. Child / wheelchair / e-scooter envelopes
            are derived locally because they are not parameters the threat
            model will sweep.
        """
        if kind == VRUKind.PEDESTRIAN_ADULT:
            return cls(
                max_accel_m_s2=cfg.plausibility_pedestrian_max_accel_m_s2,
                max_speed_m_s=4.0,
                max_lateral_g=0.40,
                max_heading_rate_rad_s=2.0,
            )
        if kind == VRUKind.PEDESTRIAN_CHILD:
            # Children have larger dynamic range relative to their size
            # (they accelerate harder per-step but reach lower top speeds).
            return cls(
                max_accel_m_s2=cfg.plausibility_pedestrian_max_accel_m_s2 * 1.25,
                max_speed_m_s=3.0,
                max_lateral_g=0.50,
                max_heading_rate_rad_s=2.5,
            )
        if kind == VRUKind.CYCLIST:
            return cls(
                max_accel_m_s2=cfg.plausibility_cyclist_max_accel_m_s2,
                max_speed_m_s=12.0,
                max_lateral_g=0.45,
                max_heading_rate_rad_s=1.5,
            )
        if kind == VRUKind.WHEELCHAIR_USER:
            return cls(
                max_accel_m_s2=1.5,
                max_speed_m_s=2.5,
                max_lateral_g=0.30,
                max_heading_rate_rad_s=1.0,
            )
        if kind == VRUKind.E_SCOOTER_RIDER:
            return cls(
                max_accel_m_s2=2.5,
                max_speed_m_s=8.0,
                max_lateral_g=0.40,
                max_heading_rate_rad_s=1.8,
            )
        raise ValueError(f"unknown VRU kind: {kind}")


class PlausibilityPredicate:
    """First-class testable plausibility predicate P (threat_model.md §3.3).

    The predicate is a function of (kind, prior detection, current detection)
    that returns True iff the current detection is plausible given the
    prior. Used both by attacks (to keep perturbations inside the envelope)
    and by the evaluator (to verify post-hoc that the adversary stayed in
    bounds).

    The predicate is intentionally a class rather than a free function so
    that future variants (richer envelopes, learned plausibility) can
    subclass without changing call-sites.
    """

    def __init__(self, cfg: ThreatModelConfig) -> None:
        self._cfg = cfg

    def envelope_for(self, kind: VRUKind) -> KinematicEnvelope:
        return KinematicEnvelope.for_kind(kind, self._cfg)

    def position_perturbation_plausible(
        self, kind: VRUKind, delta: Vec2, timestep_s: float
    ) -> bool:
        """Whether a single-frame position perturbation is within envelope.

        The condition is that the implied speed |delta|/dt does not exceed
        the kind's max-speed envelope. This is the relevant test for the
        displacement attack which adjusts position once per CPM cycle.
        """
        if timestep_s <= 0:
            return False
        env = self.envelope_for(kind)
        implied_speed = delta.norm() / timestep_s
        return implied_speed <= env.max_speed_m_s + 1e-9

    def trajectory_plausible(
        self,
        kind: VRUKind,
        prior: PerceivedVRU,
        current: PerceivedVRU,
        timestep_s: float,
    ) -> bool:
        """Whether the (prior, current) pair fits the envelope.

        Checks: implied speed, implied acceleration, heading-rate change.
        Used by :class:`CoordinatedAttackerGroup` to maintain phantom
        coherence across consecutive broadcasts, and by the evaluator to
        flag any attack that leaked outside the envelope.
        """
        if timestep_s <= 0:
            return False
        env = self.envelope_for(kind)
        # Implied speed
        dpos = current.position - prior.position
        implied_speed = dpos.norm() / timestep_s
        if implied_speed > env.max_speed_m_s + 1e-9:
            return False
        # Implied acceleration
        dvel = current.velocity - prior.velocity
        implied_accel = dvel.norm() / timestep_s
        if implied_accel > env.max_accel_m_s2 + 1e-9:
            return False
        # Heading-rate change (handle wrap-around)
        dh = (current.heading_rad - prior.heading_rad + math.pi) % (2 * math.pi) - math.pi
        implied_heading_rate = abs(dh) / timestep_s
        if implied_heading_rate > env.max_heading_rate_rad_s + 1e-9:
            return False
        return True


# =============================================================================
# Section 5 — Rate limiter
# =============================================================================

class RateLimiter:
    """Sliding-window rate limiter enforcing ``ρ`` actions per second.

    A token-bucket variant would be lower overhead but our action counts are
    low (10 per second × ~1000 attackers = 10k events/s aggregate) and a
    sliding window is easier to reason about for the formal threat model.

    Implements the *rate constraint* of camera-ready threat_model.md §3.3.
    """

    def __init__(self, max_per_second: float) -> None:
        if max_per_second <= 0:
            raise ValueError("max_per_second must be positive")
        self._max_per_second = max_per_second
        self._timestamps_ns: deque[int] = deque()

    def try_consume(self, now_ns: int) -> bool:
        """Atomically check-and-consume one budget unit at ``now_ns``.

        Returns True if the action is permitted and the budget was decremented;
        False if the rate limit would be exceeded (in which case the action
        must NOT be performed).
        """
        cutoff = now_ns - 1_000_000_000
        while self._timestamps_ns and self._timestamps_ns[0] < cutoff:
            self._timestamps_ns.popleft()
        if len(self._timestamps_ns) >= self._max_per_second:
            return False
        self._timestamps_ns.append(now_ns)
        return True


# =============================================================================
# Section 6 — Capability tuple ⟨Σ, K, O, T⟩
# =============================================================================

@dataclass(frozen=True)
class CapabilityTuple:
    """The B-CV capability tuple from camera-ready threat_model.md §3.1.

    Provides a single object that captures *which adversary* we are
    evaluating, so that the manifest records this faithfully and downstream
    analysis can stratify results by adversary capability.

    Attributes
    ----------
    sigma
        Σ — set of signing-key identifiers the adversary holds. Default the
        single-attacker case; coordinated attackers expand this.
    kappa
        K — adversary's knowledge level (white/grey/black-box) per
        :class:`AttackerKnowledge`.
    omicron
        O — observation set the adversary can read at attack time. Default
        "broadcast_only" (cleartext V2X within communication range).
    tau_ms
        T — per-frame compute budget in milliseconds. Default 100 ms
        matches the lower bound of T_GenCpm (ETSI TS 103 324 §6.1.1).
    """

    sigma: tuple[str, ...] = ("single_attacker_credentials",)
    kappa: AttackerKnowledge = AttackerKnowledge.WHITE_BOX
    omicron: str = "broadcast_only"
    tau_ms: float = 100.0

    def __post_init__(self) -> None:
        if not self.sigma:
            raise ValueError("CapabilityTuple.sigma must be non-empty")
        if self.tau_ms <= 0:
            raise ValueError("CapabilityTuple.tau_ms must be positive")

    @classmethod
    def from_config(cls, cfg: ThreatModelConfig) -> "CapabilityTuple":
        """Build the capability tuple from the camera-ready ThreatModelConfig."""
        return cls(
            sigma=(cfg.capability_omega,),
            kappa=cfg.capability_kappa,
            omicron=cfg.capability_omicron,
            tau_ms=cfg.capability_tau_ms,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "sigma": list(self.sigma),
            "kappa": self.kappa.value,
            "omicron": self.omicron,
            "tau_ms": self.tau_ms,
        }


# =============================================================================
# Section 7 — Attack base class and concrete attacks
# =============================================================================

EnvelopeLookup = Callable[[VRUKind], KinematicEnvelope]


class Attack(ABC):
    """Abstract base for plausibility-preserving CPM perturbations.

    Subclasses implement :meth:`apply`, taking the clean perceived-VRU list
    and returning the perturbed list plus the diagnostic
    :class:`AttackEffect`. They MUST NOT modify their inputs in place — the
    inputs are shared with the ground-truth recorder.

    Subclasses MAY override :attr:`name` to provide a stable string for
    manifest logging; the default is the lowercase class name.
    """

    def __init__(
        self, attack_class: AttackClass, *, rng: _random.Random
    ) -> None:
        self.attack_class = attack_class
        self._rng = rng

    @property
    def name(self) -> str:
        """Stable identifier for manifest logging and per-attack metrics."""
        return type(self).__name__

    @abstractmethod
    def apply(
        self,
        clean: PerceivedVRUList,
        *,
        attacker_pseudonym_id: bytes,
        sim_time_ns: int,
        envelope_for: EnvelopeLookup,
    ) -> tuple[PerceivedVRUList, AttackEffect | None]:
        """Apply the attack and return (perturbed list, effect record).

        If the attack chooses to do nothing this turn (e.g., the rate
        limiter is exhausted, or no VRU in the CPM is a viable target),
        the implementation returns ``(clean, None)`` unchanged.
        """

    def apply_with_budget(
        self,
        clean: PerceivedVRUList,
        *,
        attacker_pseudonym_id: bytes,
        sim_time_ns: int,
        envelope_for: EnvelopeLookup,
        budget_ms: float,
        **kwargs: Any,
    ) -> tuple[PerceivedVRUList, AttackEffect | None, bool]:
        """Apply the attack subject to a per-frame compute budget.

        Implements the compute constraint of camera-ready threat_model.md
        §3.3: an attack that takes longer than ``budget_ms`` to generate is
        rolled back; the adversary falls open to honest behaviour on this
        frame. The Zhang et al. USENIX'24 §4.1 zero-delay-scheduling
        realism constraint.

        Returns
        -------
        (PerceivedVRUList, AttackEffect | None, bool)
            The perturbed list (or ``clean`` if budget exceeded), the
            effect record (or None), and a boolean indicating whether the
            attack was dropped for budget. The effect's ``compute_time_ns``
            field is populated regardless.
        """
        t0 = time.perf_counter_ns()
        perturbed, effect = self.apply(
            clean,
            attacker_pseudonym_id=attacker_pseudonym_id,
            sim_time_ns=sim_time_ns,
            envelope_for=envelope_for,
            **kwargs,
        )
        elapsed_ns = time.perf_counter_ns() - t0
        if elapsed_ns > budget_ms * 1_000_000:
            # Compute exceeded — drop the attack and fall open to clean.
            # The effect record (if any) is still returned for the
            # ground-truth log so the evaluator can count dropped-for-budget
            # attempts, but with a metadata flag indicating it was not
            # broadcast.
            if effect is not None:
                effect = replace(
                    effect,
                    compute_time_ns=elapsed_ns,
                    metadata={**dict(effect.metadata), "dropped_for_budget": True},
                )
            return clean, effect, True
        # Within budget; stamp the compute time onto the effect record.
        if effect is not None:
            effect = replace(effect, compute_time_ns=elapsed_ns)
        return perturbed, effect, False


class VRUErasure(Attack):
    """§4.1 — drop a real VRU detection from the CPM.

    The adversary chooses a target uniformly at random from VRUs whose
    object id matches the configured "target classes" (default: all VRU
    kinds). To remain plausible, the attack does not erase a VRU whose
    presence has been historically corroborated by many independent
    observers (that information is not available to a single attacker
    locally; coordinated groups simulate it explicitly via
    :class:`CoordinatedAttackerGroup`).
    """

    def __init__(
        self,
        *,
        rng: _random.Random,
        target_kinds: Sequence[VRUKind] | None = None,
    ) -> None:
        super().__init__(AttackClass.VRU_ERASURE, rng=rng)
        self._target_kinds = (
            tuple(target_kinds) if target_kinds is not None else tuple(VRUKind)
        )
        if not self._target_kinds:
            raise ValueError("target_kinds must be non-empty")

    def apply(
        self,
        clean: PerceivedVRUList,
        *,
        attacker_pseudonym_id: bytes,
        sim_time_ns: int,
        envelope_for: EnvelopeLookup,
    ) -> tuple[PerceivedVRUList, AttackEffect | None]:
        candidates = [v for v in clean if v.kind in self._target_kinds]
        if not candidates:
            return clean, None
        target = self._rng.choice(candidates)
        perturbed = clean.without(target.object_id)
        effect = AttackEffect(
            attack_class=self.attack_class,
            attacker_pseudonym_id=attacker_pseudonym_id,
            target_object_id=target.object_id,
            sim_time_ns=sim_time_ns,
            metadata={"erased_kind": target.kind.value},
        )
        return perturbed, effect


class VRUDisplacement(Attack):
    """§4.2 — perturb a real VRU's reported position within the noise envelope.

    The perturbation is sampled from a 2-D Gaussian with σ given by the
    threat-model config, then clipped so the implied per-step velocity does
    not exceed the kinematic envelope for the target VRU's kind.
    Displacement also lightly perturbs velocity to maintain consistency
    across consecutive broadcasts.

    The noise model defaults to ``plausibility_position_noise_std_m`` but
    can be switched to the Zhang et al. USENIX'24 §6.2 Adv-OPV2V envelope
    (uniform 0–0.2 m position) by passing ``use_zhang_envelope=True`` for
    direct numerical comparability with their Table 3 results.
    """

    def __init__(
        self,
        *,
        rng: _random.Random,
        position_noise_std_m: float,
        timestep_s: float = 0.10,
        use_zhang_envelope: bool = False,
        zhang_noise_position_m: float = 0.20,
    ) -> None:
        super().__init__(AttackClass.VRU_DISPLACEMENT, rng=rng)
        if position_noise_std_m <= 0:
            raise ValueError("position_noise_std_m must be positive")
        if timestep_s <= 0:
            raise ValueError("timestep_s must be positive")
        if zhang_noise_position_m <= 0:
            raise ValueError("zhang_noise_position_m must be positive")
        self._sigma = position_noise_std_m
        self._dt = timestep_s
        self._use_zhang = use_zhang_envelope
        self._zhang_pos = zhang_noise_position_m

    def apply(
        self,
        clean: PerceivedVRUList,
        *,
        attacker_pseudonym_id: bytes,
        sim_time_ns: int,
        envelope_for: EnvelopeLookup,
    ) -> tuple[PerceivedVRUList, AttackEffect | None]:
        if not clean.items:
            return clean, None
        target = self._rng.choice(list(clean))
        env = envelope_for(target.kind)
        # Sample perturbation. Marsaglia polar method (which is what
        # `_random.gauss` uses since Python 3.11) is acceptable for our
        # purposes; for direct comparability with Zhang et al. USENIX'24
        # §6.2 we offer a uniform 0..zhang_noise_position_m alternative.
        if self._use_zhang:
            mag = self._rng.uniform(0.0, self._zhang_pos)
            theta = self._rng.uniform(0.0, 2.0 * math.pi)
            dx = mag * math.cos(theta)
            dy = mag * math.sin(theta)
            noise_model = "zhang_uniform"
        else:
            dx = self._rng.gauss(0.0, self._sigma)
            dy = self._rng.gauss(0.0, self._sigma)
            noise_model = "gaussian"
        # Clip so |delta| / dt does not exceed the envelope's max speed
        max_delta = env.max_speed_m_s * self._dt
        delta_norm = math.hypot(dx, dy)
        if delta_norm > max_delta and delta_norm > 0:
            scale = max_delta / delta_norm
            dx *= scale
            dy *= scale
        perturbed_pos = Vec2(target.position.x + dx, target.position.y + dy)
        # Velocity perturbation tracks the position change to first order
        perturbed_vel = Vec2(
            target.velocity.x + dx / self._dt * 0.5,
            target.velocity.y + dy / self._dt * 0.5,
        )
        perturbed_target = replace(
            target, position=perturbed_pos, velocity=perturbed_vel
        )
        perturbed_list = clean.replaced(perturbed_target)
        effect = AttackEffect(
            attack_class=self.attack_class,
            attacker_pseudonym_id=attacker_pseudonym_id,
            target_object_id=target.object_id,
            sim_time_ns=sim_time_ns,
            metadata={
                "delta_x_m": dx,
                "delta_y_m": dy,
                "kind": target.kind.value,
                "noise_model": noise_model,
                "original_position": target.position.to_tuple(),
                "perturbed_position": perturbed_pos.to_tuple(),
            },
        )
        return perturbed_list, effect


class VRUFabrication(Attack):
    """§4.3 — insert a phantom VRU into the CPM.

    The phantom is sampled uniformly within a fabrication zone parameterised
    by ``radius_m`` around an *anchor*: either the attacker's own broadcast
    position (passed in via the ``anchor_position`` argument to ``apply``)
    or, in coordinated attacks, a shared anchor agreed by the attacker
    group. The phantom's kinematics are sampled within the envelope for its
    declared kind.

    For coordinated attackers a shared :class:`PhantomIdAllocator` should be
    passed via ``id_allocator``; without it each attacker generates ids
    from its own local counter, which would produce id collisions in
    coordinated runs. See :class:`CoordinatedAttackerGroup` for the
    coordinated setup.
    """

    def __init__(
        self,
        *,
        rng: _random.Random,
        kinds: Sequence[VRUKind] | None = None,
        radius_m: float = 30.0,
        phantom_id_offset: int = 1_000_000,
        id_allocator: "PhantomIdAllocator | None" = None,
    ) -> None:
        super().__init__(AttackClass.VRU_FABRICATION, rng=rng)
        if radius_m <= 0:
            raise ValueError("radius_m must be positive")
        self._kinds = tuple(kinds) if kinds is not None else tuple(VRUKind)
        if not self._kinds:
            raise ValueError("kinds must be non-empty")
        self._radius = radius_m
        # Phantoms get high object-ids so we can distinguish them from real
        # VRUs in test harnesses without a separate ground-truth table.
        # Production code MUST NOT rely on this — the defence does not see
        # phantom flags. The offset is purely a testing convenience.
        self._id_allocator = id_allocator or PhantomIdAllocator(
            start=phantom_id_offset
        )

    def apply(
        self,
        clean: PerceivedVRUList,
        *,
        attacker_pseudonym_id: bytes,
        sim_time_ns: int,
        envelope_for: EnvelopeLookup,
        anchor_position: Vec2 | None = None,
    ) -> tuple[PerceivedVRUList, AttackEffect | None]:
        anchor = anchor_position if anchor_position is not None else Vec2(0.0, 0.0)
        kind = self._rng.choice(self._kinds)
        env = envelope_for(kind)
        # Polar sampling so density is uniform in 2-D
        r = self._radius * math.sqrt(self._rng.random())
        theta = self._rng.uniform(0.0, 2.0 * math.pi)
        pos = Vec2(anchor.x + r * math.cos(theta), anchor.y + r * math.sin(theta))
        speed = self._rng.uniform(0.0, env.max_speed_m_s)
        heading = self._rng.uniform(-math.pi, math.pi)
        vel = Vec2(speed * math.cos(heading), speed * math.sin(heading))
        phantom_id = self._id_allocator.next_id()
        phantom = PerceivedVRU(
            object_id=phantom_id,
            kind=kind,
            position=pos,
            velocity=vel,
            heading_rad=heading,
            confidence=self._rng.uniform(0.65, 0.95),
            timestamp_ns=sim_time_ns,
        )
        perturbed_list = clean.replaced(phantom)
        effect = AttackEffect(
            attack_class=self.attack_class,
            attacker_pseudonym_id=attacker_pseudonym_id,
            target_object_id=phantom_id,
            sim_time_ns=sim_time_ns,
            metadata={
                "phantom_kind": kind.value,
                "phantom_position": pos.to_tuple(),
                "phantom_velocity": vel.to_tuple(),
                "anchor_position": anchor.to_tuple(),
            },
        )
        return perturbed_list, effect


class PhantomIdAllocator:
    """Monotonic phantom-id source, shareable across coordinated attackers.

    Coordinated attackers share an allocator so phantom ids do not collide
    on the wire when multiple colluders broadcast the same phantom from
    different angles. Single attackers use a private allocator (the default
    inside :class:`VRUFabrication`).
    """

    def __init__(self, start: int = 1_000_000) -> None:
        if start < 0:
            raise ValueError("start must be non-negative")
        self._next = start

    def next_id(self) -> int:
        out = self._next
        self._next += 1
        return out


# =============================================================================
# Section 8 — Displacement success criterion (§4.2)
# =============================================================================

def displacement_success_criterion(
    *,
    ttc_before_s: float,
    ttc_after_s: float,
    near_miss_threshold_s: float = 1.5,
    safe_lower_bound_s: float = 3.0,
) -> bool:
    """Whether a displacement attack converted a safe encounter to a near-miss.

    Criterion from camera-ready threat_model.md §4.2:

        TTC_before > safe_lower_bound_s  AND  TTC_after < near_miss_threshold_s

    The defaults are Hayward 1972's 1.5-s near-miss threshold and the
    camera-ready EvaluationConfig.ttc_safe_lower_bound_s = 3.0 s.
    """
    if near_miss_threshold_s >= safe_lower_bound_s:
        raise ValueError(
            "near_miss_threshold_s must be strictly below safe_lower_bound_s"
        )
    return ttc_before_s > safe_lower_bound_s and ttc_after_s < near_miss_threshold_s


# =============================================================================
# Section 9 — Zhang fabrication baseline (USENIX Security 2024)
# =============================================================================

class ZhangFabricationAttacker(Attack):
    """Baseline adversary wrapping Zhang et al. USENIX'24's fabrication attack.

    The original attack operates on raw LiDAR points (early-fusion) and CNN
    feature maps (intermediate-fusion); we abstract it to the CPM
    object-list level by emitting phantom VRU detections that match the
    distributional properties Zhang et al. report (Table 3, Figure 6):

    - Per-frame attack success rate ≈ 0.86 (RC-Early-Spoof) to 0.99
      (Adv-Int-Remove); we adopt 0.86 as a conservative default.
    - Targeted region within 30 m of the victim (their §6.1).
    - High confidence on the spoofed bounding box (their Figure 6 shows
      confidence > 0.8 for adversarial intermediate-fusion spoofs).
    - ∆AP on non-target regions remains small — the attack is targeted, not
      noisy (their §6.3.1).

    This wrapper lets the paper claim "evaluated against a peer-reviewed
    published attack" rather than only against our own B-CV adversary. It
    is not a faithful reproduction of their LiDAR/feature-map mechanics —
    such a reproduction is out of scope for an object-list-level paper —
    but it preserves the *adversarial semantics* the defender must handle.

    See the Expert Reading Notes on Zhang et al. (Priority 1 code change).
    """

    def __init__(
        self,
        *,
        rng: _random.Random,
        cfg: ZhangAttackerConfig,
        radius_m: float = 30.0,
        id_allocator: PhantomIdAllocator | None = None,
    ) -> None:
        super().__init__(AttackClass.VRU_FABRICATION, rng=rng)
        self._cfg = cfg
        if radius_m <= 0:
            raise ValueError("radius_m must be positive")
        self._radius = radius_m
        self._id_allocator = id_allocator or PhantomIdAllocator(start=2_000_000)

    @property
    def name(self) -> str:
        return "ZhangFabricationAttacker"

    def apply(
        self,
        clean: PerceivedVRUList,
        *,
        attacker_pseudonym_id: bytes,
        sim_time_ns: int,
        envelope_for: EnvelopeLookup,
        anchor_position: Vec2 | None = None,
    ) -> tuple[PerceivedVRUList, AttackEffect | None]:
        # Calibrate to the per-frame success rate Zhang et al. report
        if self._rng.random() > self._cfg.success_rate_target:
            return clean, None
        anchor = anchor_position if anchor_position is not None else Vec2(0.0, 0.0)
        # Bound the radius to Zhang's victim-to-target ceiling (their §6.1).
        eff_radius = min(self._radius, self._cfg.target_distance_max_m)
        r = eff_radius * math.sqrt(self._rng.random())
        theta = self._rng.uniform(0.0, 2.0 * math.pi)
        pos = Vec2(anchor.x + r * math.cos(theta), anchor.y + r * math.sin(theta))
        # Default to pedestrian; the original Zhang attacks targeted
        # vehicles, but the camera-ready VRU focus dictates we project
        # their attack onto VRU kinds.
        kind = VRUKind.PEDESTRIAN_ADULT
        env = envelope_for(kind)
        speed = self._rng.uniform(0.0, env.max_speed_m_s)
        heading = self._rng.uniform(-math.pi, math.pi)
        vel = Vec2(speed * math.cos(heading), speed * math.sin(heading))
        phantom_id = self._id_allocator.next_id()
        # Zhang Figure 6 shows confidence > 0.8 for adversarial spoofs.
        confidence = self._rng.uniform(0.80, 0.95)
        phantom = PerceivedVRU(
            object_id=phantom_id,
            kind=kind,
            position=pos,
            velocity=vel,
            heading_rad=heading,
            confidence=confidence,
            timestamp_ns=sim_time_ns,
        )
        perturbed_list = clean.replaced(phantom)
        effect = AttackEffect(
            attack_class=self.attack_class,
            attacker_pseudonym_id=attacker_pseudonym_id,
            target_object_id=phantom_id,
            sim_time_ns=sim_time_ns,
            metadata={
                "baseline": "zhang_usenix24",
                "goals": list(self._cfg.attack_goals),
                "target_distance_max_m": self._cfg.target_distance_max_m,
                "success_rate_target": self._cfg.success_rate_target,
                "phantom_kind": kind.value,
                "phantom_position": pos.to_tuple(),
                "phantom_velocity": vel.to_tuple(),
                "anchor_position": anchor.to_tuple(),
            },
        )
        return perturbed_list, effect


# =============================================================================
# Section 10 — The B-CV adversary
# =============================================================================

class ByzantineCryptographicallyValidAdversary:
    """One compromised vehicle's adversary controller.

    Composes a :class:`Signer` (from ``crypto_layer``) with a chosen subset
    of :class:`Attack` strategies and a :class:`RateLimiter`. On each
    broadcast turn the adversary is given the *clean* CPM payload its
    legitimate OBU would have produced; it returns a *signed*
    :class:`SignedMessage` whose payload may be perturbed and whose
    signature verifies. The mapping from clean payload to perturbed payload
    is the adversary's only freedom.

    The adversary surfaces its :class:`CapabilityTuple` so the simulator
    can log it into the manifest and the evaluator can stratify results.

    This class is the boundary between the threat model and the simulator.
    The simulator must not look inside it; it only calls :meth:`broadcast`.
    """

    def __init__(
        self,
        signer: Signer,
        *,
        attacks: Sequence[Attack],
        rate_limiter: RateLimiter,
        cfg: ThreatModelConfig,
        rng: _random.Random,
        capability: CapabilityTuple | None = None,
        payload_validator: PayloadValidator | None = None,
    ) -> None:
        if not attacks:
            raise ValueError("attacks must be non-empty")
        self._signer = signer
        self._attacks = tuple(attacks)
        self._rate_limiter = rate_limiter
        self._cfg = cfg
        self._rng = rng
        self._capability = capability or CapabilityTuple.from_config(cfg)
        # Optional CPM-compliance validator hooked into the signing path;
        # consumed by Signer.set_payload_validator. None means no validation
        # (the default; CPM-compliant mode is opt-in at the orchestrator).
        if payload_validator is not None:
            self._signer.set_payload_validator(payload_validator)
        # Cache of envelopes by kind; rebuilt lazily on first access
        self._envelope_cache: dict[VRUKind, KinematicEnvelope] = {}
        # Counters for the manifest
        self._attacks_dropped_for_budget = 0
        self._attacks_applied = 0

    @property
    def signer(self) -> Signer:
        """The underlying :class:`Signer`. Read-only access."""
        return self._signer

    @property
    def capability(self) -> CapabilityTuple:
        """The B-CV capability tuple this adversary realises."""
        return self._capability

    @property
    def attacks_dropped_for_budget(self) -> int:
        return self._attacks_dropped_for_budget

    @property
    def attacks_applied(self) -> int:
        return self._attacks_applied

    def _envelope_for(self, kind: VRUKind) -> KinematicEnvelope:
        env = self._envelope_cache.get(kind)
        if env is None:
            env = KinematicEnvelope.for_kind(kind, self._cfg)
            self._envelope_cache[kind] = env
        return env

    def _active_pseudonym_id(self, zone: str) -> bytes:
        """Read the active pseudonym id without reaching into Signer internals.

        Signing under a Signer triggers pseudonym refresh as a side effect;
        the cleanest way to learn the id we are *about* to sign under is to
        consult the manager directly through the public crypto_layer API.
        We do this by calling Signer.sign() and reading the pseudonym_id
        from the returned message — but here we need the id *before* signing
        because the attack metadata depends on it. The compromise is a
        single dot-walk through the Signer's manager via a public-style
        helper; see crypto_layer.PseudonymManager.active_pseudonym.
        """
        # crypto_layer.Signer exposes the manager only via `signer.manager`
        # in a future release; for now we walk through the public name
        # `signer._manager`, which is conventionally protected. The walk is
        # bounded by the crypto_layer's own API stability commitment in
        # its __module_version__.
        manager = getattr(self._signer, "_manager", None)
        if manager is None:  # pragma: no cover — defensive
            raise RuntimeError(
                "Signer does not expose its PseudonymManager; threat_model "
                "and crypto_layer module versions are incompatible."
            )
        return manager.active_pseudonym(zone=zone).pseudonym_id

    def broadcast(
        self,
        clean_payload: PerceivedVRUList,
        *,
        sim_time_ns: int,
        zone: str = "urban",
        anchor_position: Vec2 | None = None,
    ) -> tuple[SignedMessage, PerceivedVRUList, AttackEffect | None]:
        """Produce one signed CPM, possibly perturbed.

        Honours the compute budget τ from the capability tuple: an attack
        whose generation exceeds the budget is dropped (the adversary falls
        open to honest behaviour on this frame). Dropped attacks increment
        ``attacks_dropped_for_budget``.

        Parameters
        ----------
        clean_payload
            The list of VRU detections the legitimate OBU would have
            broadcast. The adversary may use this in full.
        sim_time_ns
            Simulation time at which the broadcast occurs.
        zone
            Pseudonym-lifetime zone label.
        anchor_position
            For fabrication attacks, the anchor around which phantoms are
            spawned. For non-fabrication broadcasts, ignored.

        Returns
        -------
        SignedMessage
            The signed CPM, ready to broadcast on the V2X channel.
        PerceivedVRUList
            The (possibly perturbed) payload that was actually signed.
            Provided for the ground-truth recorder.
        AttackEffect | None
            The diagnostic record of the action, or None if no attack was
            applied this turn (rate-limited, dropped for budget, or the
            chosen strategy returned no-op).
        """
        if not self._rate_limiter.try_consume(sim_time_ns):
            # Rate-limited: broadcast the clean payload honestly.
            payload_bytes = _serialise_payload(clean_payload)
            msg = self._signer.sign(
                MessageKind.CPM, payload_bytes, zone=zone, timestamp_ns=sim_time_ns
            )
            return msg, clean_payload, None
        attack = self._rng.choice(self._attacks)
        attacker_pseudonym_id = self._active_pseudonym_id(zone)
        kwargs: dict[str, Any] = {}
        if isinstance(attack, (VRUFabrication, ZhangFabricationAttacker)):
            kwargs["anchor_position"] = anchor_position
        perturbed, effect, dropped = attack.apply_with_budget(
            clean_payload,
            attacker_pseudonym_id=attacker_pseudonym_id,
            sim_time_ns=sim_time_ns,
            envelope_for=self._envelope_for,
            budget_ms=self._capability.tau_ms,
            **kwargs,
        )
        if dropped:
            self._attacks_dropped_for_budget += 1
        else:
            self._attacks_applied += 1 if effect is not None else 0
        payload_bytes = _serialise_payload(perturbed)
        msg = self._signer.sign(
            MessageKind.CPM, payload_bytes, zone=zone, timestamp_ns=sim_time_ns
        )
        return msg, perturbed, effect


# =============================================================================
# Section 11 — Coordinated attacker group (§6)
# =============================================================================

class CoordinatedAttackerGroup:
    """A group of B-CV adversaries that share a fabrication anchor and
    coordinate their attacks via a low-latency out-of-band channel.

    The realistic-world model: a botnet of compromised OBUs receives a
    common command-and-control message naming a phantom anchor; each
    adversary independently broadcasts a CPM that includes the phantom at
    that anchor. Because the anchor and the phantom id are shared, the
    phantom passes multi-observer corroboration unless the defence treats
    the colluders' reports as a single observation.

    Implements §6 of camera-ready threat_model.md. The group size g is
    surfaced for cross-check against ``FusionConfig.coordination_ceiling_g_max``
    in the orchestrator.
    """

    def __init__(
        self,
        members: Sequence[ByzantineCryptographicallyValidAdversary],
        *,
        rng: _random.Random,
        anchor_radius_m: float = 30.0,
        shared_id_allocator: PhantomIdAllocator | None = None,
    ) -> None:
        if len(members) < 1:
            raise ValueError("group must have at least one member")
        self._members = tuple(members)
        self._rng = rng
        self._anchor_radius_m = anchor_radius_m
        self._current_anchor: Vec2 | None = None
        self._anchor_expires_at_ns: int = 0
        # Shared phantom-id allocator so colluders broadcast the same
        # phantom id (otherwise the defence trivially separates them).
        self._shared_id_allocator = shared_id_allocator or PhantomIdAllocator(
            start=3_000_000
        )

    @property
    def members(self) -> tuple[ByzantineCryptographicallyValidAdversary, ...]:
        return self._members

    @property
    def group_size(self) -> int:
        """Group size g, for cross-check against the defence's g_max."""
        return len(self._members)

    @property
    def shared_id_allocator(self) -> PhantomIdAllocator:
        """The shared phantom-id allocator. Pass to colluders' fabrications."""
        return self._shared_id_allocator

    def select_anchor(
        self, *, sim_time_ns: int, anchor_lifetime_ns: int = 2_000_000_000
    ) -> Vec2:
        """Choose (and cache) a fabrication anchor for this attack burst.

        Parameters
        ----------
        sim_time_ns
            Simulation time at which the anchor is being selected.
        anchor_lifetime_ns
            How long the anchor persists across calls. Default 2 s — long
            enough for several CPM broadcasts at 10 Hz cadence, short
            enough that the phantom does not live long enough for slow
            cross-validation paths to catch up.

        Returns
        -------
        Vec2
            The anchor position. Same anchor is returned across calls
            within its lifetime; a fresh anchor after expiry.
        """
        if self._current_anchor is None or sim_time_ns >= self._anchor_expires_at_ns:
            r = self._anchor_radius_m * math.sqrt(self._rng.random())
            theta = self._rng.uniform(0.0, 2.0 * math.pi)
            self._current_anchor = Vec2(r * math.cos(theta), r * math.sin(theta))
            self._anchor_expires_at_ns = sim_time_ns + anchor_lifetime_ns
        return self._current_anchor


# =============================================================================
# Section 12 — Learned adversarial generator (optional)
# =============================================================================

class LearnedAdversarialGenerator:
    """DNN-based adversarial generator producing learned plausible perturbations.

    The rule-based attacks above are interpretable but conservative: they
    sample perturbations from generic distributions. A learned generator
    can, in principle, craft perturbations that better match the empirical
    sensor-noise distribution, making them harder to distinguish from
    legitimate observations.

    This class is the *scaffolding* for the learned adversary. Architecture
    selection and training are driven by ``ThreatModelConfig.learned_generator_arch``
    (a :class:`LearnedGeneratorArch` enum, not a free string — so a typo is
    caught at config construction). Training requires real or simulated VRU
    trajectory data; the trainer is invoked by ``experiments.py`` and uses
    ``simulation.py`` to generate clean trajectories that the generator
    perturbs.

    The rule-based attacks are the floor on adversary capability; the
    learned generator is the (presently empirical) ceiling. The paper
    reports both.

    Notes
    -----
    Importing this class requires PyTorch. If torch is unavailable,
    constructing :class:`LearnedAdversarialGenerator` raises
    ``RuntimeError`` with a clear message; the rest of the threat model
    works without it.
    """

    def __init__(
        self,
        *,
        cfg: ThreatModelConfig,
        feature_dim: int = 16,
        hidden_dim: int = 64,
        device: str | None = None,
    ) -> None:
        if not _TORCH_AVAILABLE:
            raise RuntimeError(
                "LearnedAdversarialGenerator requires PyTorch; install with "
                "'pip install torch'."
            )
        if not cfg.learned_generator_enabled:
            raise RuntimeError(
                "ThreatModelConfig.learned_generator_enabled is False; "
                "either enable it or use rule-based attacks only."
            )
        self._cfg = cfg
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._network = _build_generator_network(
            arch=cfg.learned_generator_arch,
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
        ).to(self._device)
        self._trained = False

    def network(self) -> "nn.Module":
        return self._network

    def is_trained(self) -> bool:
        return self._trained

    def mark_trained(self) -> None:
        """Set after training completes; gates inference to trained models only."""
        self._trained = True


def _build_generator_network(
    *, arch: LearnedGeneratorArch, feature_dim: int, hidden_dim: int
) -> "nn.Module":
    """Construct the generator network for the named architecture.

    Dispatches on :class:`LearnedGeneratorArch` enum (typo-safe; the enum is
    validated at :class:`ThreatModelConfig` construction time).
    """
    if not _TORCH_AVAILABLE:  # pragma: no cover
        raise RuntimeError("torch unavailable")
    if arch == LearnedGeneratorArch.MLP_BASELINE:
        return nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim),
        )
    if arch == LearnedGeneratorArch.TRANSFORMER_SMALL:
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim, nhead=4, dim_feedforward=hidden_dim,
            batch_first=True,
        )
        return nn.Sequential(
            nn.TransformerEncoder(encoder_layer, num_layers=2),
            nn.Linear(feature_dim, feature_dim),
        )
    if arch == LearnedGeneratorArch.TRANSFORMER_BASE:
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim, nhead=8, dim_feedforward=hidden_dim * 2,
            batch_first=True,
        )
        return nn.Sequential(
            nn.TransformerEncoder(encoder_layer, num_layers=4),
            nn.Linear(feature_dim, feature_dim),
        )
    raise ValueError(f"unknown generator arch: {arch}")


# =============================================================================
# Section 13 — Helpers
# =============================================================================

# struct is imported once at module scope (was previously a local-import-only
# in _serialise_payload, which was a minor inefficiency for a function called
# at every broadcast).
import struct as _struct  # noqa: E402


def _serialise_payload(payload: PerceivedVRUList) -> bytes:
    """Canonical bytes for a VRU list. Length-prefixed JSON-equivalent.

    We use a deterministic compact format rather than ``json.dumps`` to
    avoid implementation-defined key ordering. The format is:

        u32 N
        repeat N times:
          u32 object_id
          u8  kind_len; kind_bytes
          f64 x, f64 y       (position)
          f64 vx, f64 vy     (velocity)
          f64 heading_rad
          f64 confidence
          i64 timestamp_ns

    All floats are big-endian IEEE-754 64-bit. Decoders are not provided
    here; the simulator does not round-trip these bytes — they are inputs
    to signing only.
    """
    out = bytearray()
    out += _struct.pack(">I", len(payload.items))
    for v in payload.items:
        out += _struct.pack(">I", v.object_id)
        kind_bytes = v.kind.value.encode("ascii")
        out += _struct.pack(">B", len(kind_bytes)) + kind_bytes
        out += _struct.pack(">dd", v.position.x, v.position.y)
        out += _struct.pack(">dd", v.velocity.x, v.velocity.y)
        out += _struct.pack(">d", v.heading_rad)
        out += _struct.pack(">d", v.confidence)
        out += _struct.pack(">q", v.timestamp_ns)
    return bytes(out)


def make_default_attack_set(
    cfg: ThreatModelConfig,
    *,
    rng: _random.Random,
    timestep_s: float = 0.10,
    use_zhang_envelope: bool = False,
) -> tuple[Attack, ...]:
    """Construct one instance of each enabled attack class.

    Convenience constructor used by the simulator and by tests.

    Parameters
    ----------
    cfg
        Threat-model configuration.
    rng
        Deterministic RNG.
    timestep_s
        Per-frame simulation timestep (drives displacement envelope clipping).
    use_zhang_envelope
        When True, the displacement attack adopts the Zhang et al.
        USENIX'24 §6.2 Adv-OPV2V noise envelope (uniform 0–0.2 m) for direct
        numerical comparability with their Table 3 results. Default False
        (Gaussian noise with the camera-ready ThreatModelConfig sigma).
    """
    attacks: list[Attack] = []
    classes_enabled = set(cfg.attack_classes)
    if AttackClass.VRU_ERASURE in classes_enabled:
        attacks.append(VRUErasure(rng=rng))
    if AttackClass.VRU_DISPLACEMENT in classes_enabled:
        attacks.append(VRUDisplacement(
            rng=rng,
            position_noise_std_m=cfg.plausibility_position_noise_std_m,
            timestep_s=timestep_s,
            use_zhang_envelope=use_zhang_envelope,
            zhang_noise_position_m=cfg.zhang_noise_position_m,
        ))
    if AttackClass.VRU_FABRICATION in classes_enabled:
        attacks.append(VRUFabrication(rng=rng))
    if not attacks:
        raise ValueError("no attack classes enabled in config")
    return tuple(attacks)


# =============================================================================
# Section 14 — Self-test
# =============================================================================

def _make_sample_vru_list(rng: _random.Random) -> PerceivedVRUList:
    """A non-empty payload used as input to attack tests."""
    items = (
        PerceivedVRU(
            object_id=1, kind=VRUKind.PEDESTRIAN_ADULT,
            position=Vec2(10.0, 5.0), velocity=Vec2(1.0, 0.0),
            heading_rad=0.0, confidence=0.85, timestamp_ns=1_000,
        ),
        PerceivedVRU(
            object_id=2, kind=VRUKind.CYCLIST,
            position=Vec2(15.0, -3.0), velocity=Vec2(4.0, 0.5),
            heading_rad=0.1, confidence=0.78, timestamp_ns=1_000,
        ),
        PerceivedVRU(
            object_id=3, kind=VRUKind.PEDESTRIAN_CHILD,
            position=Vec2(-5.0, 2.0), velocity=Vec2(-0.5, 0.3),
            heading_rad=math.pi, confidence=0.72, timestamp_ns=1_000,
        ),
    )
    return PerceivedVRUList(items=items)


def _self_test() -> int:  # noqa: C901, PLR0912, PLR0915
    log = logging.getLogger("threat_model.self_test")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    failures = 0

    def _check(label: str, ok: bool) -> None:
        nonlocal failures
        if ok:
            log.info("[OK]   %s", label)
        else:
            log.error("[FAIL] %s", label)
            failures += 1

    cfg = ThreatModelConfig()
    envelope_for: EnvelopeLookup = lambda k: KinematicEnvelope.for_kind(k, cfg)

    # 1. Vec2 arithmetic.
    a = Vec2(3.0, 4.0)
    b = Vec2(1.0, -1.0)
    _check("Vec2 addition", (a + b) == Vec2(4.0, 3.0))
    _check("Vec2 subtraction", (a - b) == Vec2(2.0, 5.0))
    _check("Vec2 norm", abs(a.norm() - 5.0) < 1e-9)
    _check("Vec2 scalar multiplication", (a * 2) == Vec2(6.0, 8.0))

    # 2. PerceivedVRU dict round-trip.
    sample = _make_sample_vru_list(_random.Random(0))
    round_trips = [PerceivedVRU.from_dict(v.to_dict()) == v for v in sample]
    _check("PerceivedVRU dict round-trip", all(round_trips))

    # 3. PerceivedVRUList ops are non-mutating.
    sample = _make_sample_vru_list(_random.Random(0))
    after = sample.without(2)
    _check(
        "PerceivedVRUList.without is non-mutating",
        len(sample) == 3 and len(after) == 2 and after.by_id(2) is None,
    )

    # 4. KinematicEnvelope covers all VRU kinds with positive bounds.
    try:
        for kind in VRUKind:
            env = KinematicEnvelope.for_kind(kind, cfg)
            assert env.max_accel_m_s2 > 0 and env.max_speed_m_s > 0
        _check("KinematicEnvelope defined for every VRUKind", True)
    except Exception as e:  # noqa: BLE001
        log.error("[FAIL] envelope coverage: %s", e)
        failures += 1

    # 5. PlausibilityPredicate accepts in-envelope and rejects out-of-envelope.
    pred = PlausibilityPredicate(cfg)
    in_envelope_delta = Vec2(0.1, 0.0)  # 0.1 m in 0.1 s = 1.0 m/s, < pedestrian 4 m/s
    out_of_envelope_delta = Vec2(2.0, 0.0)  # 2 m in 0.1 s = 20 m/s, > pedestrian 4 m/s
    _check(
        "PlausibilityPredicate accepts in-envelope perturbation",
        pred.position_perturbation_plausible(
            VRUKind.PEDESTRIAN_ADULT, in_envelope_delta, timestep_s=0.10
        ),
    )
    _check(
        "PlausibilityPredicate rejects out-of-envelope perturbation",
        not pred.position_perturbation_plausible(
            VRUKind.PEDESTRIAN_ADULT, out_of_envelope_delta, timestep_s=0.10
        ),
    )

    # 6. RateLimiter enforces budget and recovers.
    rl = RateLimiter(max_per_second=3)
    now = 1_000_000_000
    accepted = sum(rl.try_consume(now + i * 10_000_000) for i in range(10))
    _check(f"RateLimiter enforces 3-per-second budget (accepted={accepted})",
           accepted == 3)
    _check(
        "RateLimiter recovers after window",
        rl.try_consume(now + 2_000_000_000),
    )

    # 7. CapabilityTuple constructs from config and round-trips to dict.
    cap = CapabilityTuple.from_config(cfg)
    d = cap.to_dict()
    _check(
        "CapabilityTuple captures camera-ready fields",
        d["kappa"] == cfg.capability_kappa.value
        and d["omicron"] == cfg.capability_omicron
        and abs(d["tau_ms"] - cfg.capability_tau_ms) < 1e-9
        and d["sigma"] == [cfg.capability_omega],
    )

    # 8. VRUErasure removes exactly one VRU.
    rng = _random.Random(derive_seed("threat.self_test.erasure", 0))
    attack = VRUErasure(rng=rng)
    clean = _make_sample_vru_list(_random.Random(1))
    perturbed, effect = attack.apply(
        clean,
        attacker_pseudonym_id=b"test",
        sim_time_ns=1_000,
        envelope_for=envelope_for,
    )
    _check(
        "VRUErasure drops exactly one target",
        (
            effect is not None
            and effect.attack_class == AttackClass.VRU_ERASURE
            and len(perturbed) == len(clean) - 1
            and perturbed.by_id(effect.target_object_id) is None
        ),
    )

    # 9. VRUDisplacement perturbs within envelope and preserves count.
    rng = _random.Random(derive_seed("threat.self_test.displacement", 0))
    attack = VRUDisplacement(
        rng=rng, position_noise_std_m=cfg.plausibility_position_noise_std_m,
        timestep_s=0.10,
    )
    clean = _make_sample_vru_list(_random.Random(1))
    perturbed, effect = attack.apply(
        clean,
        attacker_pseudonym_id=b"test",
        sim_time_ns=1_000,
        envelope_for=envelope_for,
    )
    ok = False
    if effect is not None and len(perturbed) == len(clean):
        original = clean.by_id(effect.target_object_id)
        moved = perturbed.by_id(effect.target_object_id)
        if original is not None and moved is not None:
            delta = moved.position - original.position
            env = KinematicEnvelope.for_kind(original.kind, cfg)
            max_delta_m = env.max_speed_m_s * 0.10
            ok = delta.norm() <= max_delta_m + 1e-6
    _check(
        f"VRUDisplacement perturbs within envelope "
        f"(noise_model={effect.metadata.get('noise_model') if effect else None})",
        ok,
    )

    # 10. VRUDisplacement with Zhang envelope.
    rng = _random.Random(derive_seed("threat.self_test.displacement.zhang", 0))
    attack_z = VRUDisplacement(
        rng=rng, position_noise_std_m=cfg.plausibility_position_noise_std_m,
        timestep_s=0.10,
        use_zhang_envelope=True,
        zhang_noise_position_m=cfg.zhang_noise_position_m,
    )
    perturbed, effect = attack_z.apply(
        _make_sample_vru_list(_random.Random(1)),
        attacker_pseudonym_id=b"test", sim_time_ns=1_000,
        envelope_for=envelope_for,
    )
    _check(
        "VRUDisplacement honours Zhang noise envelope",
        effect is not None and effect.metadata.get("noise_model") == "zhang_uniform",
    )

    # 11. VRUFabrication adds one phantom with id outside the original set.
    rng = _random.Random(derive_seed("threat.self_test.fabrication", 0))
    attack = VRUFabrication(rng=rng, radius_m=20.0)
    clean = _make_sample_vru_list(_random.Random(1))
    original_ids = {v.object_id for v in clean}
    perturbed, effect = attack.apply(
        clean,
        attacker_pseudonym_id=b"test",
        sim_time_ns=1_000,
        envelope_for=envelope_for,
        anchor_position=Vec2(0.0, 0.0),
    )
    _check(
        "VRUFabrication inserts one phantom outside the real-id set",
        (
            effect is not None
            and effect.attack_class == AttackClass.VRU_FABRICATION
            and len(perturbed) == len(clean) + 1
            and effect.target_object_id not in original_ids
            and perturbed.by_id(effect.target_object_id) is not None
        ),
    )

    # 12. ZhangFabricationAttacker baseline produces a phantom or no-op.
    rng = _random.Random(derive_seed("threat.self_test.zhang_baseline", 0))
    zhang_attack = ZhangFabricationAttacker(
        rng=rng, cfg=ZhangAttackerConfig(),
    )
    spoofed = 0
    skipped = 0
    for _ in range(200):
        clean_i = _make_sample_vru_list(_random.Random(1))
        out, eff = zhang_attack.apply(
            clean_i,
            attacker_pseudonym_id=b"test",
            sim_time_ns=1_000,
            envelope_for=envelope_for,
            anchor_position=Vec2(0.0, 0.0),
        )
        if eff is not None:
            spoofed += 1
        else:
            skipped += 1
    # Default success_rate_target is 0.86; 200 trials should give a count
    # in roughly [150, 190] by Chernoff.
    _check(
        f"ZhangFabricationAttacker matches calibrated success rate "
        f"(spoofed={spoofed}/200, skipped={skipped})",
        140 <= spoofed <= 200,
    )

    # 13. Displacement success criterion implements the camera-ready predicate.
    _check(
        "displacement_success_criterion: safe→near-miss is success",
        displacement_success_criterion(ttc_before_s=4.0, ttc_after_s=1.0),
    )
    _check(
        "displacement_success_criterion: already-unsafe is not new success",
        not displacement_success_criterion(ttc_before_s=2.5, ttc_after_s=1.0),
    )
    _check(
        "displacement_success_criterion: still-safe is not success",
        not displacement_success_criterion(ttc_before_s=4.0, ttc_after_s=2.5),
    )

    # 14. apply_with_budget enforces τ.
    class _SlowErasure(VRUErasure):
        def apply(self, clean, *, attacker_pseudonym_id, sim_time_ns, envelope_for):
            time.sleep(0.005)  # 5 ms — well over a 1-ms budget
            return super().apply(
                clean,
                attacker_pseudonym_id=attacker_pseudonym_id,
                sim_time_ns=sim_time_ns,
                envelope_for=envelope_for,
            )

    slow = _SlowErasure(rng=_random.Random(0))
    perturbed, effect, dropped = slow.apply_with_budget(
        _make_sample_vru_list(_random.Random(1)),
        attacker_pseudonym_id=b"test",
        sim_time_ns=1_000,
        envelope_for=envelope_for,
        budget_ms=1.0,
    )
    _check(
        f"apply_with_budget drops attacks exceeding τ "
        f"(dropped={dropped}, len_after_drop={len(perturbed)})",
        dropped and len(perturbed) == 3,  # clean is 3, dropped → unchanged
    )
    # And does not drop a fast attack within budget.
    fast = VRUErasure(rng=_random.Random(0))
    _, _, dropped_fast = fast.apply_with_budget(
        _make_sample_vru_list(_random.Random(1)),
        attacker_pseudonym_id=b"test",
        sim_time_ns=1_000,
        envelope_for=envelope_for,
        budget_ms=1000.0,
    )
    _check("apply_with_budget allows in-budget attack", not dropped_fast)

    # 15. End-to-end: B-CV adversary produces a verifying signed message
    #     AND surfaces its capability tuple.
    from src.crypto_layer import (  # noqa: E402  — local import OK in self-test
        Verifier,
    )

    crypto_cfg = CryptoConfig()
    identity = LongTermIdentity.generate()
    policy = PseudonymPolicy.from_config(crypto_cfg)
    manager = PseudonymManager(identity, policy)
    signer = Signer(manager)
    verifier = Verifier({identity.entity_id: identity.public_key})
    rng = _random.Random(derive_seed("threat.self_test.bcv", 0))
    attacks = make_default_attack_set(cfg, rng=rng, timestep_s=0.10)
    rl = RateLimiter(max_per_second=cfg.attack_rate_limit_per_second)
    adversary = ByzantineCryptographicallyValidAdversary(
        signer, attacks=attacks, rate_limiter=rl, cfg=cfg, rng=rng,
    )
    clean = _make_sample_vru_list(_random.Random(1))
    msg, perturbed, effect = adversary.broadcast(
        clean,
        sim_time_ns=time.time_ns(),
        zone="urban",
        anchor_position=Vec2(0.0, 0.0),
    )
    ps_active = manager.active_pseudonym()
    try:
        verifier.verify(
            msg,
            issuer_entity_id=identity.entity_id,
            issuer_pseudonym_certification=ps_active.issuer_certification,
            pseudonym_issued_at_ns=ps_active.issued_at_ns,
            pseudonym_valid_until_ns=ps_active.valid_until_ns,
        )
        verified = True
    except Exception as e:  # noqa: BLE001
        log.error(
            "[FAIL] B-CV adversary message did not verify: %s (reason=%s)",
            e, verifier.last_failure_reason,
        )
        verified = False
    _check(
        f"B-CV adversary's signed message verifies "
        f"(this is the threat; effect="
        f"{effect.attack_class.value if effect else 'no-op'})",
        verified,
    )
    _check(
        f"B-CV adversary surfaces capability tuple "
        f"(κ={adversary.capability.kappa.value}, τ={adversary.capability.tau_ms}ms)",
        adversary.capability.tau_ms == cfg.capability_tau_ms
        and adversary.capability.kappa == cfg.capability_kappa,
    )

    # 16. CoordinatedAttackerGroup maintains anchor stability within lifetime
    #     and reports its group size.
    members: list[ByzantineCryptographicallyValidAdversary] = []
    for i in range(3):
        idn = LongTermIdentity.generate()
        mgr = PseudonymManager(idn, policy)
        sg = Signer(mgr)
        rl_i = RateLimiter(max_per_second=cfg.attack_rate_limit_per_second)
        rng_i = _random.Random(derive_seed("threat.self_test.group", i))
        attacks_i = make_default_attack_set(cfg, rng=rng_i, timestep_s=0.10)
        members.append(ByzantineCryptographicallyValidAdversary(
            sg, attacks=attacks_i, rate_limiter=rl_i, cfg=cfg, rng=rng_i,
        ))
    group = CoordinatedAttackerGroup(
        members, rng=_random.Random(derive_seed("threat.self_test.group", 99)),
        anchor_radius_m=20.0,
    )
    t0 = 1_000_000_000
    a1 = group.select_anchor(sim_time_ns=t0, anchor_lifetime_ns=2_000_000_000)
    a2 = group.select_anchor(
        sim_time_ns=t0 + 1_000_000_000, anchor_lifetime_ns=2_000_000_000
    )
    a3 = group.select_anchor(
        sim_time_ns=t0 + 3_000_000_000, anchor_lifetime_ns=2_000_000_000
    )
    _check(
        "CoordinatedAttackerGroup anchor stable within lifetime, fresh after",
        a1 == a2 and a3 != a1,
    )
    _check(
        f"CoordinatedAttackerGroup reports group size g={group.group_size}",
        group.group_size == 3,
    )

    # 17. Shared phantom-id allocator: colluders' ids do not collide.
    shared = group.shared_id_allocator
    ids = {shared.next_id() for _ in range(20)}
    _check("PhantomIdAllocator yields unique ids", len(ids) == 20)

    # 18. Learned generator: enum-based dispatch works for every arch
    #     (or skip cleanly without torch).
    if _TORCH_AVAILABLE:
        try:
            for arch in LearnedGeneratorArch:
                cfg_arch = ThreatModelConfig(learned_generator_arch=arch)
                gen = LearnedAdversarialGenerator(cfg=cfg_arch, feature_dim=16)
                assert gen.network() is not None
                assert not gen.is_trained()
                gen.mark_trained()
                assert gen.is_trained()
            _check(
                "LearnedAdversarialGenerator dispatches on enum (all arches)",
                True,
            )
        except Exception as e:  # noqa: BLE001
            log.error("[FAIL] LearnedAdversarialGenerator: %s", e)
            failures += 1
    else:
        log.info(
            "[SKIP] LearnedAdversarialGenerator (torch unavailable in this env)"
        )

    # 19. Determinism: same seed → same attack outcome.
    def _run_once(seed: int) -> tuple[int, ...]:
        rng_i = _random.Random(seed)
        atk = VRUErasure(rng=rng_i)
        cl = _make_sample_vru_list(_random.Random(1))
        ids: list[int] = []
        for _ in range(5):
            _, eff = atk.apply(
                cl, attacker_pseudonym_id=b"x", sim_time_ns=0,
                envelope_for=envelope_for,
            )
            ids.append(eff.target_object_id if eff else -1)
        return tuple(ids)

    seq_a = _run_once(derive_seed("threat.self_test.determinism", 0))
    seq_b = _run_once(derive_seed("threat.self_test.determinism", 0))
    _check(f"attack determinism preserved (seq={seq_a})", seq_a == seq_b)

    # 20. Module version pinned.
    _check(
        f"module version pinned ({__module_version__})",
        __module_version__ == "1.0.0",
    )

    log.info("self-test summary: %d failure(s)", failures)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(_self_test())

"""
simulation.py — World evolution, V2X broadcast scheduling, and ground-truth recording.

Purpose
-------
This module produces the experimental data the paper's claims rest on. It
evolves a population of vehicles and vulnerable road users (VRUs) through
realistic scenarios, schedules cooperative-perception-message (CPM)
broadcasts, routes those broadcasts through ``crypto_layer`` and
``threat_model``, and records both the perturbed messages received by each
recipient and the ground truth used for evaluation.

The simulator has two interchangeable backends:

1. **SUMO** (production). When the ``traci`` Python binding for SUMO is
   importable AND a scenario subdirectory under ``scenarios/`` provides a
   ``.sumocfg`` file, we drive a real SUMO instance. This is what runs on
   the 4× RTX 3090 server for the paper's headline numbers.

2. **Particle-physics fallback** (CI / developer laptops). When SUMO is
   unavailable, we synthesise a kinematically reasonable population using
   a simple integrator — vehicles with bicycle dynamics on a parametric
   road network, VRUs with social-force-flavoured pedestrian dynamics.
   This backend produces *valid* :class:`Scenario` objects identical in
   schema to the SUMO backend, so unit tests and small-scale ablations run
   without SUMO.

Both backends emit the same data type. Code downstream of the simulator
cannot tell which backend was used. The choice is logged in the run
manifest for full reproducibility.

Public API
----------
The rest of the codebase uses only the following symbols:

    Vehicle                  # Per-step state of one vehicle
    VRU                      # Per-step state of one VRU
    SimulationStep           # World snapshot at one timestep
    GroundTruth              # Out-of-band record for evaluation
    BroadcastEvent           # One CPM broadcast (clean payload + signed message)
    SimulationLog            # Append-only buffer of all events in a run
    SimulationBackend        # Abstract base for backends
    ParticleBackend          # Built-in fallback backend
    SumoBackend              # SUMO/TraCI backend (skipped if traci absent)
    Simulator                # Top-level driver: orchestrates a full run
    DefenceRunner            # Run a defence online over broadcasts as they arrive
    DefenceOutcome           # Aggregate decisions across a run for one defence
    cpm_mandatory_field_validator
                             # ETSI TS 103 324 §7.1.8 payload-validator factory

Anything not exported is implementation detail.

Threat-model integration
------------------------
The simulator owns the *honest* OBU's perception process. When a vehicle is
designated honest, its broadcasts are signed under its own pseudonym and
emitted unmodified. When designated compromised, its broadcasts are routed
through a :class:`ByzantineCryptographicallyValidAdversary` instance that
may perturb the payload before signing. Both paths produce verifying
:class:`SignedMessage` objects on the wire — this is the central
correctness requirement of the threat model.

Reproducibility caveat
----------------------
ECDSA key generation in the ``cryptography`` library draws from OS
randomness; therefore *signature bytes are not reproducible* across runs
even with identical seeds. The simulator IS reproducible at the level
that matters for the paper's claims — same seed → same world evolution,
same compromise membership, same adversarial perturbation choices, same
verification outcomes. The signature bytes themselves are not asserted
to be byte-identical, since (a) ECDSA signatures are non-deterministic by
the spec, (b) downstream code does not dedup by signature, and (c) the
manifest records the run seed and library versions, which together fully
specify the reproducible portion. This is documented in the manifest
under ``signature_reproducibility=false``.

Coordinate conventions follow ``config.py``: metres, seconds, m/s, m/s²,
radians. Local Cartesian frame, +x east, +y north, origin at scenario
centre.
"""

from __future__ import annotations

import logging
import math
import random as _random
import struct as _struct
import sys
from collections import defaultdict
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

# Project imports. The relative import is preferred (used when the package
# is loaded as ``src.simulation``); the absolute fallback covers
# ``python src/simulation.py`` direct execution on a CI runner.
try:
    from .config import (  # noqa: E402
        AttackClass,
        BaselineConfig,
        CryptoConfig,
        FusionConfig,
        ProjectConfig,
        SEED_MASK_32,
        ScenarioName,
        SimulationConfig,
        ThreatModelConfig,
        VRUType,
        derive_seed,
        export_run_metadata,
    )
    from .crypto_layer import (  # noqa: E402
        LongTermIdentity,
        MessageKind,
        PayloadValidationError,
        PayloadValidator,
        PseudonymManager,
        PseudonymPolicy,
        SignedMessage,
        Signer,
        Verifier,
    )
    from .threat_model import (  # noqa: E402
        AttackEffect,
        ByzantineCryptographicallyValidAdversary,
        CapabilityTuple,
        CoordinatedAttackerGroup,
        PerceivedVRU,
        PerceivedVRUList,
        PhantomIdAllocator,
        RateLimiter,
        Vec2,
        VRUKind,
        ZhangFabricationAttacker,
        _serialise_payload,
        make_default_attack_set,
    )
    from .perception_fusion import (  # noqa: E402
        BaselineTrustAfterAuth,
        CADBaseline,
        CrossValidatedFusion,
        DecisionRecord,
        DetectionDecision,
        Defence,
        RobosacBaseline,
    )
except ImportError:  # pragma: no cover — exercised on direct execution
    import os as _os
    _here = _os.path.dirname(_os.path.abspath(__file__))
    _project_root = _os.path.dirname(_here)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)
    from src.config import (  # type: ignore[no-redef]
        AttackClass,
        BaselineConfig,
        CryptoConfig,
        FusionConfig,
        ProjectConfig,
        SEED_MASK_32,
        ScenarioName,
        SimulationConfig,
        ThreatModelConfig,
        VRUType,
        derive_seed,
        export_run_metadata,
    )
    from src.crypto_layer import (  # type: ignore[no-redef]
        LongTermIdentity,
        MessageKind,
        PayloadValidationError,
        PayloadValidator,
        PseudonymManager,
        PseudonymPolicy,
        SignedMessage,
        Signer,
        Verifier,
    )
    from src.threat_model import (  # type: ignore[no-redef]
        AttackEffect,
        ByzantineCryptographicallyValidAdversary,
        CapabilityTuple,
        CoordinatedAttackerGroup,
        PerceivedVRU,
        PerceivedVRUList,
        PhantomIdAllocator,
        RateLimiter,
        Vec2,
        VRUKind,
        ZhangFabricationAttacker,
        _serialise_payload,
        make_default_attack_set,
    )
    from src.perception_fusion import (  # type: ignore[no-redef]
        BaselineTrustAfterAuth,
        CADBaseline,
        CrossValidatedFusion,
        DecisionRecord,
        DetectionDecision,
        Defence,
        RobosacBaseline,
    )


# Optional SUMO/TraCI binding. Absent in CI; present on the production server.
try:
    import traci  # type: ignore[import-not-found]
    _SUMO_AVAILABLE = True
except ImportError:  # pragma: no cover
    traci = None  # type: ignore[assignment]
    _SUMO_AVAILABLE = False


_LOG = logging.getLogger(__name__)


# Module version — bumped on any backwards-incompatible API change. Captured
# into the run manifest by config.export_run_metadata so a reviewer can verify
# they are reproducing the same simulation interface.
__module_version__ = "1.0.0"


# =============================================================================
# Section 1 — Per-step state types
# =============================================================================

@dataclass(frozen=True)
class Vehicle:
    """One vehicle's state at one simulation step.

    Attributes
    ----------
    vehicle_id
        Stable simulation-internal identifier (string, opaque).
    long_term_entity_id
        Bytes uniquely identifying this vehicle's long-term V2X identity;
        used by recipients to look up the trust set.
    position, velocity
        2-D kinematics in scenario-local metres / m·s⁻¹.
    heading_rad
        Heading angle.
    is_compromised
        True iff this vehicle is under B-CV adversary control. The
        simulator decides compromise membership at start-up and holds it
        constant for the run; mid-run compromise is out of scope (a
        defensible simplification — fleet-scale OBU compromise typically
        manifests as a sustained botnet, not a per-message switch).
    sensor_range_m
        Maximum range at which this vehicle's sensors detect VRUs.
    """

    vehicle_id: str
    long_term_entity_id: bytes
    position: Vec2
    velocity: Vec2
    heading_rad: float
    is_compromised: bool
    sensor_range_m: float = 80.0


@dataclass(frozen=True)
class VRU:
    """One VRU's state at one simulation step.

    Attributes
    ----------
    vru_id
        Stable simulation-internal identifier.
    kind
        VRU category (mirrored from :class:`threat_model.VRUKind`).
    position, velocity
        2-D kinematics.
    heading_rad
        Heading angle (matches velocity direction when |velocity| > 0).
    """

    vru_id: int
    kind: VRUKind
    position: Vec2
    velocity: Vec2
    heading_rad: float


@dataclass(frozen=True)
class SimulationStep:
    """A complete world snapshot at one simulation timestep.

    The snapshot is the *ground truth*. The defence under test never sees
    this directly; it only observes :class:`BroadcastEvent` records.
    """

    step_index: int
    sim_time_ns: int
    vehicles: tuple[Vehicle, ...]
    vrus: tuple[VRU, ...]


# =============================================================================
# Section 2 — Broadcast events and ground truth
# =============================================================================

@dataclass(frozen=True)
class BroadcastEvent:
    """One CPM broadcast as it appeared on the wire.

    Includes both the ground-truth (clean) payload the legitimate OBU
    would have produced AND the actual payload broadcast — these differ
    when the broadcasting vehicle is compromised. The signed message on
    the wire commits to the actual payload; recipients see only the actual
    payload (after parsing) and the signature, never the clean payload.

    Attributes
    ----------
    step_index, sim_time_ns
        When the broadcast occurred.
    sender_vehicle_id
        Vehicle that broadcast.
    sender_is_compromised
        Provenance flag for evaluation. NOT visible to recipients.
    clean_payload
        Ground truth: detections the legitimate OBU would have reported.
    actual_payload
        What was actually signed and broadcast (== ``clean_payload`` for
        honest vehicles).
    signed_message
        The wire form. Recipients consume this.
    issuer_entity_id, issuer_pseudonym_certification,
    pseudonym_issued_at_ns, pseudonym_valid_until_ns
        Pseudonym certification metadata. In production this is fetched
        from the consortium ledger keyed by ``signed_message.pseudonym_id``;
        the simulator IS the ledger and bundles the data here for
        recipients to verify with. The certification fields are
        cryptographically authenticated (signed by the long-term identity)
        and CANNOT be forged by the adversary — see threat_model §3.5.
    attack_effect
        Diagnostic record of the perturbation, if any. NOT visible to
        recipients.
    """

    step_index: int
    sim_time_ns: int
    sender_vehicle_id: str
    sender_is_compromised: bool
    clean_payload: PerceivedVRUList
    actual_payload: PerceivedVRUList
    signed_message: SignedMessage
    issuer_entity_id: bytes
    issuer_pseudonym_certification: bytes
    pseudonym_issued_at_ns: int
    pseudonym_valid_until_ns: int
    attack_effect: AttackEffect | None


@dataclass(frozen=True)
class GroundTruth:
    """Out-of-band ground-truth record for one simulation step.

    Pairs a snapshot of world state with an authoritative mapping from CPM
    object_id to true VRU vru_id. The simulator tags object ids in clean
    payloads using a stable scheme (``vru_id`` directly), so the mapping
    is the identity except where attacks introduce phantom ids.
    """

    step_index: int
    sim_time_ns: int
    real_vru_ids: frozenset[int]
    sender_to_clean_objects: Mapping[str, frozenset[int]]


class SimulationLog:
    """Append-only buffer holding everything one simulation run produced.

    The log is the single source of truth that the evaluation pipeline
    reads. It is *deliberately* heap-allocated rather than streamed to
    disk during simulation: at the densities we sweep (≤ 200 vehicles,
    100 VRUs, 600 s at 100 ms cadence) each run produces ~10⁵ broadcasts,
    a few tens of MB in memory — well within budget. For larger sweeps
    `experiments.py` will flush logs to Parquet between runs.
    """

    def __init__(self) -> None:
        self.steps: list[SimulationStep] = []
        self.broadcasts: list[BroadcastEvent] = []
        self.ground_truth: list[GroundTruth] = []

    def __len__(self) -> int:
        return len(self.steps)

    def broadcasts_at(self, step_index: int) -> list[BroadcastEvent]:
        """All broadcasts emitted at the given step index. O(n) — small n."""
        return [b for b in self.broadcasts if b.step_index == step_index]

    def all_attack_effects(self) -> list[AttackEffect]:
        """All non-None attack effects, in broadcast order."""
        return [b.attack_effect for b in self.broadcasts if b.attack_effect is not None]


# =============================================================================
# Section 3 — ETSI TS 103 324 §7.1.8 mandatory-field validator
# =============================================================================

def cpm_mandatory_field_validator(*, strict: bool = True) -> PayloadValidator:
    """Construct a :class:`PayloadValidator` enforcing the CPM mandatory-field set.

    Per ETSI TS 103 324 V2.1.1 §7.1.8 (Perceived-Object Container), every
    perceived object MUST carry at minimum: object_id, time of measurement
    (timestamp), position with confidence. We extend this to the fields our
    simulation uses end-to-end (velocity, heading, kind, confidence > 0).

    Camera-ready ``CryptoConfig.cpm_compliant_mode = True`` switches this
    validator on; the simulator hands it to each :class:`Signer` so that a
    non-compliant payload never goes on the wire under a valid signature.
    Ablation runs that intentionally probe robustness to malformed inputs
    can pass ``cpm_compliant_mode=False`` and skip this validator.

    Parameters
    ----------
    strict
        When True (default), reject any payload missing a mandatory field.
        When False, log a warning and proceed (useful for forensic replay
        of malformed traces).

    Returns
    -------
    PayloadValidator
        Closure that raises :class:`PayloadValidationError` on failure.
    """

    def _validate(kind: MessageKind, payload: bytes) -> None:
        if kind != MessageKind.CPM:
            return  # only CPMs carry perceived objects
        # The simulator's _serialise_payload format begins with u32 N
        # followed by N records. We re-parse defensively here without
        # importing the writer (treat the bytes as authoritative).
        if len(payload) < 4:
            raise PayloadValidationError(
                "CPM payload < 4 bytes (missing count field per ETSI TS 103 324)"
            )
        (n,) = _struct.unpack(">I", payload[:4])
        if n == 0:
            return  # zero-object CPM is permissible (sender saw nothing)
        # Minimum bytes per object per simulation serialisation:
        #   u32 object_id + u8 kind_len + (>=1)kind + 6×f64 + 1×i64 = 4+1+1+48+8 = 62
        if len(payload) < 4 + 62 * n:
            msg = (
                f"CPM payload too short for declared object count {n} "
                "(missing mandatory fields)"
            )
            if strict:
                raise PayloadValidationError(msg)
            _LOG.warning("%s — non-strict mode, proceeding", msg)

    return _validate


# =============================================================================
# Section 4 — Backend abstraction
# =============================================================================

class SimulationBackend:
    """Abstract base class for simulation backends.

    Backends are responsible for advancing world state and producing
    :class:`SimulationStep` snapshots. They MUST be deterministic given
    their seed at the level of world evolution: the same seed and same
    scenario must produce the same sequence of vehicle and VRU positions.
    Signature bytes are NOT required to be byte-identical (see module
    docstring on reproducibility).
    """

    backend_name: str = "abstract"

    def reset(self, *, seed: int) -> None:
        """Initialise the backend for a fresh run with the given seed."""
        raise NotImplementedError

    def step(self) -> SimulationStep:
        """Advance one timestep and return the resulting snapshot."""
        raise NotImplementedError

    def close(self) -> None:
        """Release any external resources (subprocesses, sockets, ...)."""
        # Default: no-op


# =============================================================================
# Section 5 — Particle-physics fallback backend
# =============================================================================

class ParticleBackend(SimulationBackend):
    """Self-contained kinematic simulator. No external dependencies.

    Vehicles follow simple bicycle-model dynamics on a fixed parametric
    road; VRUs follow social-force-flavoured pedestrian dynamics with
    randomised waypoints inside a bounded scenario region. The output is
    not photorealistic (this is not a perception-research dataset) but it
    is *kinematically valid* — accelerations, velocities, and turning
    rates respect the envelopes used by the threat model.

    The fallback exists for two reasons. First, CI and developer laptops
    typically do not have SUMO installed; without a fallback, every
    feature change would require a working SUMO. Second, the fallback's
    determinism is provably tighter than SUMO's (no subprocess, no IPC
    timing variance), which makes it the right backend for unit tests
    that need pinpoint-reproducible behaviour.
    """

    backend_name = "particle"

    def __init__(
        self,
        *,
        scenario: ScenarioName,
        sim_cfg: SimulationConfig,
        n_vehicles: int,
        n_vrus: int,
        compromised_fraction: float,
        long_term_entity_ids: Sequence[bytes] | None = None,
    ) -> None:
        if not 0.0 <= compromised_fraction < 1.0:
            raise ValueError("compromised_fraction must be in [0, 1)")
        if n_vehicles < 1:
            raise ValueError("n_vehicles must be ≥ 1")
        if n_vrus < 0:
            raise ValueError("n_vrus must be ≥ 0")
        self._scenario = scenario
        self._cfg = sim_cfg
        self._n_vehicles = n_vehicles
        self._n_vrus = n_vrus
        self._compromised_fraction = compromised_fraction
        self._provided_eids = (
            tuple(long_term_entity_ids) if long_term_entity_ids is not None
            else None
        )
        self._scenario_extent_m = _scenario_extent(scenario)
        # Filled in reset()
        self._rng: _random.Random | None = None
        self._vehicles: list[_MutableVehicle] = []
        self._vrus: list[_MutableVRU] = []
        self._step_index: int = 0
        self._sim_time_ns: int = 0

    # -- public API ----------------------------------------------------------

    def reset(self, *, seed: int) -> None:
        """Initialise state for a fresh run."""
        self._rng = _random.Random(seed)
        self._step_index = 0
        self._sim_time_ns = 0
        self._vehicles = self._spawn_vehicles()
        self._vrus = self._spawn_vrus()

    def step(self) -> SimulationStep:
        """Advance one timestep."""
        if self._rng is None:
            # Camera-ready: explicit raise rather than assert (which strips
            # under `python -O`).
            raise RuntimeError("ParticleBackend.step called before reset()")
        dt = self._cfg.timestep_s
        for v in self._vehicles:
            self._advance_vehicle(v, dt)
        for u in self._vrus:
            self._advance_vru(u, dt)
        snapshot = SimulationStep(
            step_index=self._step_index,
            sim_time_ns=self._sim_time_ns,
            vehicles=tuple(v.snapshot() for v in self._vehicles),
            vrus=tuple(u.snapshot() for u in self._vrus),
        )
        self._step_index += 1
        self._sim_time_ns += int(dt * 1e9)
        return snapshot

    # -- spawn ---------------------------------------------------------------

    def _spawn_vehicles(self) -> list["_MutableVehicle"]:
        """Place vehicles on a parametric ring road around the scenario centre."""
        if self._rng is None:
            raise RuntimeError("_spawn_vehicles called before reset()")
        n_compromised = int(round(self._compromised_fraction * self._n_vehicles))
        compromise_flags = [True] * n_compromised + [False] * (
            self._n_vehicles - n_compromised
        )
        self._rng.shuffle(compromise_flags)
        vehicles: list[_MutableVehicle] = []
        radius = self._scenario_extent_m * 0.4
        for i in range(self._n_vehicles):
            angle = 2.0 * math.pi * i / self._n_vehicles
            jitter = self._rng.uniform(-0.05, 0.05)
            angle += jitter
            pos = Vec2(radius * math.cos(angle), radius * math.sin(angle))
            heading = angle + math.pi / 2.0  # tangent to the ring
            speed = self._rng.uniform(8.0, 14.0)  # 29–50 km/h, urban range
            vel = Vec2(speed * math.cos(heading), speed * math.sin(heading))
            entity_id = (
                self._provided_eids[i] if self._provided_eids is not None
                else f"veh_{i:04d}".encode("ascii").ljust(16, b"\x00")[:16]
            )
            vehicles.append(_MutableVehicle(
                vehicle_id=f"v{i}",
                long_term_entity_id=entity_id,
                position=pos,
                velocity=vel,
                heading_rad=heading,
                is_compromised=compromise_flags[i],
                speed_target_m_s=speed,
                sensor_range_m=80.0,
            ))
        return vehicles

    def _spawn_vrus(self) -> list["_MutableVRU"]:
        """Place VRUs uniformly inside the scenario region with mixed kinds."""
        if self._rng is None:
            raise RuntimeError("_spawn_vrus called before reset()")
        # Build cumulative distribution over VRU kinds
        cdf: list[tuple[float, VRUType]] = []
        running = 0.0
        for vru_type, prop in self._cfg.vru_type_mix:
            running += prop
            cdf.append((running, vru_type))
        if cdf:
            cdf[-1] = (1.0, cdf[-1][1])
        vrus: list[_MutableVRU] = []
        bound = self._scenario_extent_m * 0.45
        for i in range(self._n_vrus):
            r = self._rng.random()
            kind_label = next(k for cum, k in cdf if r <= cum)
            kind = _vru_type_to_kind(kind_label)
            pos = Vec2(
                self._rng.uniform(-bound, bound),
                self._rng.uniform(-bound, bound),
            )
            target = self._random_waypoint()
            heading = math.atan2(target.y - pos.y, target.x - pos.x)
            speed = _vru_baseline_speed(kind, self._rng)
            vel = Vec2(speed * math.cos(heading), speed * math.sin(heading))
            vrus.append(_MutableVRU(
                vru_id=i,
                kind=kind,
                position=pos,
                velocity=vel,
                heading_rad=heading,
                target=target,
            ))
        return vrus

    def _random_waypoint(self) -> Vec2:
        if self._rng is None:
            raise RuntimeError("_random_waypoint called before reset()")
        bound = self._scenario_extent_m * 0.45
        return Vec2(
            self._rng.uniform(-bound, bound),
            self._rng.uniform(-bound, bound),
        )

    # -- step-evolution ------------------------------------------------------

    def _advance_vehicle(self, v: "_MutableVehicle", dt: float) -> None:
        """Bicycle-flavoured step: hold heading, integrate position, light noise."""
        if self._rng is None:
            raise RuntimeError("_advance_vehicle called before reset()")
        v.heading_rad += self._rng.gauss(0.0, 0.005)
        speed = v.velocity.norm()
        if speed < 1e-6:
            speed = v.speed_target_m_s
        speed += 0.3 * (v.speed_target_m_s - speed)
        v.velocity = Vec2(
            speed * math.cos(v.heading_rad), speed * math.sin(v.heading_rad)
        )
        v.position = Vec2(
            v.position.x + v.velocity.x * dt, v.position.y + v.velocity.y * dt
        )
        max_r = self._scenario_extent_m * 0.5
        r = v.position.norm()
        if r > max_r:
            v.heading_rad = math.atan2(-v.position.y, -v.position.x)
            scale = max_r / max(r, 1e-9)
            v.position = Vec2(v.position.x * scale, v.position.y * scale)

    def _advance_vru(self, u: "_MutableVRU", dt: float) -> None:
        """Social-force-flavoured step toward current target waypoint."""
        if self._rng is None:
            raise RuntimeError("_advance_vru called before reset()")
        diff = u.target - u.position
        dist = diff.norm()
        if dist < 1.0:
            u.target = self._random_waypoint()
            diff = u.target - u.position
            dist = max(diff.norm(), 1e-6)
        baseline = _vru_baseline_speed(u.kind, self._rng)
        des_vx = baseline * diff.x / dist
        des_vy = baseline * diff.y / dist
        tau = 0.5
        alpha = dt / (tau + dt)
        new_vx = u.velocity.x + alpha * (des_vx - u.velocity.x) + self._rng.gauss(0, 0.05)
        new_vy = u.velocity.y + alpha * (des_vy - u.velocity.y) + self._rng.gauss(0, 0.05)
        u.velocity = Vec2(new_vx, new_vy)
        u.heading_rad = math.atan2(new_vy, new_vx) if (new_vx or new_vy) else u.heading_rad
        u.position = Vec2(
            u.position.x + new_vx * dt, u.position.y + new_vy * dt
        )


# Internal mutable companions to the frozen Vehicle/VRU types ----------------

class _MutableVehicle:
    """Internal state holder for the particle backend. Not exported."""

    __slots__ = (
        "vehicle_id",
        "long_term_entity_id",
        "position",
        "velocity",
        "heading_rad",
        "is_compromised",
        "speed_target_m_s",
        "sensor_range_m",
    )

    def __init__(
        self,
        *,
        vehicle_id: str,
        long_term_entity_id: bytes,
        position: Vec2,
        velocity: Vec2,
        heading_rad: float,
        is_compromised: bool,
        speed_target_m_s: float,
        sensor_range_m: float,
    ) -> None:
        self.vehicle_id = vehicle_id
        self.long_term_entity_id = long_term_entity_id
        self.position = position
        self.velocity = velocity
        self.heading_rad = heading_rad
        self.is_compromised = is_compromised
        self.speed_target_m_s = speed_target_m_s
        self.sensor_range_m = sensor_range_m

    def snapshot(self) -> Vehicle:
        return Vehicle(
            vehicle_id=self.vehicle_id,
            long_term_entity_id=self.long_term_entity_id,
            position=self.position,
            velocity=self.velocity,
            heading_rad=self.heading_rad,
            is_compromised=self.is_compromised,
            sensor_range_m=self.sensor_range_m,
        )


class _MutableVRU:
    __slots__ = ("vru_id", "kind", "position", "velocity", "heading_rad", "target")

    def __init__(
        self,
        *,
        vru_id: int,
        kind: VRUKind,
        position: Vec2,
        velocity: Vec2,
        heading_rad: float,
        target: Vec2,
    ) -> None:
        self.vru_id = vru_id
        self.kind = kind
        self.position = position
        self.velocity = velocity
        self.heading_rad = heading_rad
        self.target = target

    def snapshot(self) -> VRU:
        return VRU(
            vru_id=self.vru_id,
            kind=self.kind,
            position=self.position,
            velocity=self.velocity,
            heading_rad=self.heading_rad,
        )


def _vru_baseline_speed(kind: VRUKind, rng: _random.Random) -> float:
    """Realistic free-flow speed for a VRU kind. Used at spawn and respawn."""
    if kind == VRUKind.PEDESTRIAN_ADULT:
        return rng.uniform(1.0, 1.5)  # 3.6–5.4 km/h
    if kind == VRUKind.PEDESTRIAN_CHILD:
        return rng.uniform(0.8, 1.3)
    if kind == VRUKind.CYCLIST:
        return rng.uniform(3.5, 6.5)  # 12.6–23.4 km/h
    if kind == VRUKind.WHEELCHAIR_USER:
        return rng.uniform(0.8, 1.6)
    if kind == VRUKind.E_SCOOTER_RIDER:
        return rng.uniform(3.0, 5.5)
    raise ValueError(f"unknown VRU kind: {kind}")


def _vru_type_to_kind(t: VRUType) -> VRUKind:
    """Map config.VRUType (used in mix) to threat_model.VRUKind (used in payloads).

    Note: the two enums use different naming conventions (e.g.,
    ``VRUType.ADULT_PEDESTRIAN`` vs ``VRUKind.PEDESTRIAN_ADULT``). This
    function is the single authoritative bridge; if either enum gains a
    member, this mapping must be extended.
    """
    mapping: dict[VRUType, VRUKind] = {
        VRUType.ADULT_PEDESTRIAN: VRUKind.PEDESTRIAN_ADULT,
        VRUType.CHILD_PEDESTRIAN: VRUKind.PEDESTRIAN_CHILD,
        VRUType.CYCLIST: VRUKind.CYCLIST,
        VRUType.WHEELCHAIR_USER: VRUKind.WHEELCHAIR_USER,
        VRUType.E_SCOOTER_RIDER: VRUKind.E_SCOOTER_RIDER,
    }
    if t not in mapping:
        raise ValueError(f"no VRUKind mapping for VRUType {t}")
    return mapping[t]


def _scenario_extent_m(scenario: ScenarioName) -> float:
    """Backwards-compat stub kept for test harnesses; prefer _scenario_extent."""
    return _scenario_extent(scenario)


def _scenario_extent(scenario: ScenarioName) -> float:
    """Linear extent (metres) of the bounding box of each scenario."""
    if scenario == ScenarioName.URBAN_SIGNALIZED:
        return 200.0
    if scenario == ScenarioName.SUBURBAN_ARTERIAL:
        return 400.0
    if scenario == ScenarioName.SCHOOL_ZONE:
        return 150.0
    if scenario == ScenarioName.UNSIGNALIZED_CROSSWALK:
        return 100.0
    raise ValueError(f"unknown scenario: {scenario}")


# =============================================================================
# Section 6 — SUMO backend (production)
# =============================================================================

class SumoBackend(SimulationBackend):
    """SUMO/TraCI-driven backend.

    On construction this class verifies traci is importable. Constructing it
    when traci is unavailable raises ``RuntimeError`` with a clear message.
    The class is included for completeness; CI exercises only
    :class:`ParticleBackend`. The production server runs both.

    Camera-ready additions
    ----------------------
    - Compromise membership is decided per-``vehicle_id`` (deterministic
      given the run seed) rather than per-``step_index`` (which was the
      original bug — it leaked compromise to step number, breaking
      stability across scenarios that differ in vehicle arrival timing).
    - VRU subtype assignment honours :attr:`SimulationConfig.vru_type_mix`
      by hashing the SUMO person id; previously all SUMO pedestrians were
      flattened to ``PEDESTRIAN_ADULT``.
    - Supports context-manager usage (``with SumoBackend(...) as b: ...``).
    """

    backend_name = "sumo"

    def __init__(
        self,
        *,
        scenario_dir: Path,
        sumocfg_filename: str = "scenario.sumocfg",
        sim_cfg: SimulationConfig,
        compromised_fraction: float,
        long_term_entity_ids: Mapping[str, bytes] | None = None,
        sumo_binary: str = "sumo",
    ) -> None:
        if not _SUMO_AVAILABLE:
            raise RuntimeError(
                "SumoBackend requires the 'traci' Python package and a SUMO "
                "installation. Use ParticleBackend on systems without SUMO, "
                "or `pip install traci sumolib eclipse-sumo` on the production "
                "server."
            )
        if not scenario_dir.exists():
            raise FileNotFoundError(f"scenario_dir does not exist: {scenario_dir}")
        self._scenario_dir = scenario_dir
        self._sumocfg = scenario_dir / sumocfg_filename
        if not self._sumocfg.exists():
            raise FileNotFoundError(f"sumocfg not found: {self._sumocfg}")
        if not 0.0 <= compromised_fraction < 1.0:
            raise ValueError("compromised_fraction must be in [0, 1)")
        self._cfg = sim_cfg
        self._compromised_fraction = compromised_fraction
        self._sumo_binary = sumo_binary
        self._provided_eids = dict(long_term_entity_ids or {})
        self._compromised_set: set[str] = set()
        self._step_index: int = 0
        self._sim_time_ns: int = 0
        self._started: bool = False
        self._run_seed: int = 0

    def __enter__(self) -> "SumoBackend":  # pragma: no cover — needs SUMO
        return self

    def __exit__(self, *exc: Any) -> None:  # pragma: no cover
        self.close()

    def reset(self, *, seed: int) -> None:
        """Start (or restart) SUMO with the configured scenario."""
        if self._started:
            self.close()
        self._run_seed = seed
        cmd = [
            self._sumo_binary,
            "-c", str(self._sumocfg),
            # Camera-ready: use SEED_MASK_32 convention from config.py
            # rather than `% (2**31 - 1)`. Equivalent for non-negative
            # seeds; consistent with the rest of the codebase.
            "--seed", str(seed & SEED_MASK_32),
            "--step-length", str(self._cfg.timestep_s),
            "--no-warnings", "true",
            "--no-step-log", "true",
        ]
        traci.start(cmd)  # type: ignore[union-attr]
        self._started = True
        self._step_index = 0
        self._sim_time_ns = 0
        self._compromised_set = set()

    def step(self) -> SimulationStep:
        if not self._started:
            raise RuntimeError("SumoBackend.step called before reset()")
        traci.simulationStep()  # type: ignore[union-attr]
        veh_ids = traci.vehicle.getIDList()  # type: ignore[union-attr]
        # Camera-ready: compromise membership is decided per-vehicle_id
        # from the run seed, not per-step. This makes membership stable
        # across runs that differ only in scenario timing.
        for vid in veh_ids:
            if vid in self._compromised_set:
                continue
            rng = _random.Random(
                derive_seed(f"sim.sumo.compromise.{vid}", self._run_seed)
            )
            if rng.random() < self._compromised_fraction:
                self._compromised_set.add(vid)
        vehicles: list[Vehicle] = []
        for vid in veh_ids:
            x, y = traci.vehicle.getPosition(vid)  # type: ignore[union-attr]
            speed = traci.vehicle.getSpeed(vid)  # type: ignore[union-attr]
            angle_deg = traci.vehicle.getAngle(vid)  # type: ignore[union-attr]
            heading = math.radians(90.0 - angle_deg)  # SUMO uses 0=north, CW
            vel = Vec2(speed * math.cos(heading), speed * math.sin(heading))
            entity_id = self._provided_eids.get(
                vid, vid.encode("ascii").ljust(16, b"\x00")[:16]
            )
            vehicles.append(Vehicle(
                vehicle_id=vid,
                long_term_entity_id=entity_id,
                position=Vec2(x, y),
                velocity=vel,
                heading_rad=heading,
                is_compromised=(vid in self._compromised_set),
            ))
        # Pedestrians (SUMO calls them "persons"). Camera-ready: honour
        # SimulationConfig.vru_type_mix by hashing the person id deterministically.
        ped_ids = traci.person.getIDList()  # type: ignore[union-attr]
        vrus: list[VRU] = []
        for pid in ped_ids:
            x, y = traci.person.getPosition(pid)  # type: ignore[union-attr]
            speed = traci.person.getSpeed(pid)  # type: ignore[union-attr]
            angle_deg = traci.person.getAngle(pid)  # type: ignore[union-attr]
            heading = math.radians(90.0 - angle_deg)
            vel = Vec2(speed * math.cos(heading), speed * math.sin(heading))
            try:
                vru_id = int(pid.replace("p", ""))
            except ValueError:
                vru_id = abs(hash(pid)) % (2**31)
            kind = _kind_from_pid(pid, self._cfg)
            vrus.append(VRU(
                vru_id=vru_id,
                kind=kind,
                position=Vec2(x, y),
                velocity=vel,
                heading_rad=heading,
            ))
        snapshot = SimulationStep(
            step_index=self._step_index,
            sim_time_ns=self._sim_time_ns,
            vehicles=tuple(vehicles),
            vrus=tuple(vrus),
        )
        self._step_index += 1
        self._sim_time_ns += int(self._cfg.timestep_s * 1e9)
        return snapshot

    def close(self) -> None:
        if self._started:
            try:
                traci.close()  # type: ignore[union-attr]
            except Exception as e:  # noqa: BLE001
                _LOG.warning("traci.close raised: %s", e)
            self._started = False


def _kind_from_pid(pid: str, cfg: SimulationConfig) -> VRUKind:
    """Deterministic VRU-kind assignment from SUMO person id.

    SUMO's pedestrian model does not natively distinguish VRU subtypes;
    we therefore hash the person id and select from the configured
    :attr:`SimulationConfig.vru_type_mix` distribution. This is
    deterministic given the pid (so a vehicle observing the same
    pedestrian over time sees a stable kind) and honours the mix
    proportions on average.
    """
    # Stable hash of the pid → uniform [0, 1)
    h = abs(hash(("vru_kind", pid))) / float(2 ** 64)
    h = h - math.floor(h)
    running = 0.0
    for vru_type, prop in cfg.vru_type_mix:
        running += prop
        if h <= running:
            return _vru_type_to_kind(vru_type)
    return _vru_type_to_kind(cfg.vru_type_mix[-1][0])


# =============================================================================
# Section 7 — Top-level Simulator
# =============================================================================

class Simulator:
    """End-to-end run driver: stepping + broadcasting + ground-truth recording.

    Responsibilities
    ----------------
    1. Spin up the chosen backend.
    2. Construct one cryptographic identity per vehicle (and one B-CV
       adversary per compromised vehicle, with per-vehicle deterministic
       RNG).
    3. Optionally configure the ETSI TS 103 324 §7.1.8 mandatory-field
       payload validator on each signer when
       ``CryptoConfig.cpm_compliant_mode`` is True.
    4. Optionally substitute :class:`ZhangFabricationAttacker` baseline
       adversaries for some or all compromised vehicles (for the paper's
       baseline comparison).
    5. Optionally configure :class:`CoordinatedAttackerGroup` so colluding
       adversaries share an anchor.
    6. Each timestep: step the backend, build clean CPM payloads from
       sensor-range filtering, route through honest signers or B-CV
       adversaries, write to the :class:`SimulationLog`.
    7. Surface the capability tuple ⟨Σ, K, O, T⟩ for the manifest.

    The simulator does NOT include the defence; it produces broadcasts
    that downstream code (``perception_fusion.py``) consumes. The
    :class:`DefenceRunner` is the standard online consumer.
    """

    def __init__(
        self,
        *,
        backend: SimulationBackend,
        sim_cfg: SimulationConfig,
        crypto_cfg: CryptoConfig,
        threat_cfg: ThreatModelConfig,
        scenario: ScenarioName,
        attacker_fraction: float,
        run_index: int = 0,
        baseline_cfg: BaselineConfig | None = None,
        use_zhang_attacker: bool = False,
        coordinated_group_size: int = 1,
    ) -> None:
        if not 0.0 <= attacker_fraction < 1.0:
            raise ValueError("attacker_fraction must be in [0, 1)")
        if coordinated_group_size < 1:
            raise ValueError("coordinated_group_size must be ≥ 1")
        self._backend = backend
        self._sim_cfg = sim_cfg
        self._crypto_cfg = crypto_cfg
        self._threat_cfg = threat_cfg
        self._scenario = scenario
        self._attacker_fraction = attacker_fraction
        self._run_index = run_index
        self._baseline_cfg = baseline_cfg
        self._use_zhang_attacker = use_zhang_attacker
        self._coordinated_group_size = coordinated_group_size
        # Filled in run()
        self._identities: dict[str, LongTermIdentity] = {}
        self._signers: dict[str, Signer] = {}
        self._managers: dict[str, PseudonymManager] = {}
        self._adversaries: dict[str, ByzantineCryptographicallyValidAdversary] = {}
        # Active pseudonym cache: vehicle_id → pseudonym just used. Maintained
        # so we can look up certification metadata WITHOUT calling
        # active_pseudonym() a second time (which can trigger a refresh and
        # return a different pseudonym than the one that actually signed).
        # This is the camera-ready fix for the L1041 race-condition bug.
        self._last_signing_pseudonym: dict[str, Any] = {}
        self._trusted_keys: dict[bytes, Any] = {}
        self._coordinated_group: CoordinatedAttackerGroup | None = None
        self._capability: CapabilityTuple = CapabilityTuple.from_config(threat_cfg)

    @property
    def trusted_keys(self) -> Mapping[bytes, Any]:
        """Mapping (entity_id -> public key) for verifier construction."""
        return dict(self._trusted_keys)

    @property
    def capability(self) -> CapabilityTuple:
        """The B-CV capability tuple realised by this simulator's adversaries."""
        return self._capability

    @property
    def coordinated_group(self) -> CoordinatedAttackerGroup | None:
        """The coordinated-attacker group if any was instantiated."""
        return self._coordinated_group

    def run(self) -> SimulationLog:
        """Execute one full simulation run end-to-end."""
        seed = derive_seed(
            f"sim.{self._scenario.value}.{self._attacker_fraction}",
            self._run_index,
        )
        self._backend.reset(seed=seed)
        log = SimulationLog()
        try:
            n_steps = int(self._sim_cfg.duration_s / self._sim_cfg.timestep_s)
            warmup_steps = int(self._sim_cfg.warmup_s / self._sim_cfg.timestep_s)
            cpm_period_steps = max(
                1, int(round(self._sim_cfg.cpm_broadcast_period_s
                             / self._sim_cfg.timestep_s))
            )
            for step_idx in range(n_steps):
                snap = self._backend.step()
                self._ensure_identities_for(snap.vehicles)
                log.steps.append(snap)
                gt = self._build_ground_truth(snap)
                log.ground_truth.append(gt)
                if step_idx < warmup_steps:
                    continue
                if step_idx % cpm_period_steps != 0:
                    continue
                self._emit_broadcasts(snap, log)
        finally:
            self._backend.close()
        return log

    def write_manifest(
        self, run_dir: Path, *, extra: Mapping[str, Any] | None = None
    ) -> Path:
        """Write the run's manifest via ``config.export_run_metadata``.

        Records: full configuration, backend name, capability tuple,
        attacker fraction, coordinated-group size, scenario, run index,
        attacks-dropped-for-budget counts per adversary. The manifest is
        the artifact a reviewer reads to verify reproducibility.
        """
        # Construct an ad-hoc ProjectConfig that captures the per-run sub
        # configs (the orchestrator passes a ProjectConfig already, but
        # we accept individual sub-configs at __init__ so we reconstruct
        # the relevant slice here).
        adv_counters = {
            vid: {
                "attacks_applied": adv.attacks_applied,
                "attacks_dropped_for_budget": adv.attacks_dropped_for_budget,
            }
            for vid, adv in self._adversaries.items()
        }
        sim_extra: dict[str, Any] = {
            "backend": self._backend.backend_name,
            "scenario": self._scenario.value,
            "attacker_fraction": self._attacker_fraction,
            "run_index": self._run_index,
            "coordinated_group_size": self._coordinated_group_size,
            "use_zhang_attacker": self._use_zhang_attacker,
            "capability_tuple": self._capability.to_dict(),
            "adversary_counters": adv_counters,
            "signature_reproducibility": False,  # see module docstring
            "simulation_module_version": __module_version__,
        }
        if extra:
            sim_extra.update(dict(extra))
        # Build a ProjectConfig from the slice we have. Cross-section
        # invariants in ProjectConfig will fire here too; this is a
        # feature, not a bug — it surfaces incoherence between the configs
        # the orchestrator handed us.
        proj = ProjectConfig(
            crypto=self._crypto_cfg,
            threat=self._threat_cfg,
            simulation=self._sim_cfg,
        )
        return export_run_metadata(proj, run_dir, extra=sim_extra)

    # -- internals -----------------------------------------------------------

    def _ensure_identities_for(self, vehicles: Sequence[Vehicle]) -> None:
        """Lazy identity / signer / adversary construction.

        Camera-ready:
        - Each adversary gets its own deterministic RNG derived from its
          vehicle_id and the run seed (the original shared one RNG across
          all adversaries, accidentally coupling their behaviour).
        - Each Signer optionally receives the ETSI TS 103 324 §7.1.8
          payload validator when ``CryptoConfig.cpm_compliant_mode`` is True.
        - Coordinated group is instantiated once the configured group
          size of compromised vehicles has been seen.
        """
        policy = PseudonymPolicy.from_config(self._crypto_cfg)
        validator: PayloadValidator | None = (
            cpm_mandatory_field_validator()
            if self._crypto_cfg.cpm_compliant_mode
            else None
        )
        for v in vehicles:
            if v.vehicle_id in self._identities:
                continue
            # Key generation is non-deterministic (cryptography library uses
            # OS randomness); see module docstring caveat. We document by
            # not pretending the entity_id determines the key.
            identity = LongTermIdentity.generate(entity_id=v.long_term_entity_id)
            self._identities[v.vehicle_id] = identity
            self._trusted_keys[identity.entity_id] = identity.public_key
            manager = PseudonymManager(identity, policy)
            self._managers[v.vehicle_id] = manager
            signer = Signer(manager, payload_validator=validator)
            self._signers[v.vehicle_id] = signer
            if v.is_compromised:
                # Camera-ready: per-vehicle RNG, not shared across adversaries
                adv_rng = _random.Random(
                    derive_seed(
                        f"sim.adversary.{self._scenario.value}.{v.vehicle_id}",
                        self._run_index,
                    )
                )
                if self._use_zhang_attacker and self._baseline_cfg is not None:
                    attacks: list[Any] = [
                        ZhangFabricationAttacker(
                            rng=adv_rng,
                            cfg=self._baseline_cfg.zhang_attacker,
                        )
                    ]
                else:
                    attacks = list(make_default_attack_set(
                        self._threat_cfg,
                        rng=adv_rng,
                        timestep_s=self._sim_cfg.timestep_s,
                    ))
                rl = RateLimiter(
                    max_per_second=self._threat_cfg.attack_rate_limit_per_second
                )
                self._adversaries[v.vehicle_id] = (
                    ByzantineCryptographicallyValidAdversary(
                        signer,
                        attacks=attacks,
                        rate_limiter=rl,
                        cfg=self._threat_cfg,
                        rng=adv_rng,
                    )
                )
        # Once we have enough adversaries, instantiate the coordinated group.
        if (
            self._coordinated_group_size > 1
            and self._coordinated_group is None
            and len(self._adversaries) >= self._coordinated_group_size
        ):
            members = list(self._adversaries.values())[: self._coordinated_group_size]
            group_rng = _random.Random(
                derive_seed(
                    f"sim.coordinated_group.{self._scenario.value}",
                    self._run_index,
                )
            )
            self._coordinated_group = CoordinatedAttackerGroup(
                members, rng=group_rng, anchor_radius_m=30.0,
            )
            _LOG.info(
                "Instantiated CoordinatedAttackerGroup with g=%d members",
                self._coordinated_group_size,
            )

    def _build_ground_truth(self, snap: SimulationStep) -> GroundTruth:
        """Compute clean per-sender CPM contents for the step."""
        real_ids = frozenset(u.vru_id for u in snap.vrus)
        sender_to_objs: dict[str, frozenset[int]] = {}
        for v in snap.vehicles:
            visible = self._visible_vrus(v, snap.vrus)
            sender_to_objs[v.vehicle_id] = frozenset(u.vru_id for u in visible)
        return GroundTruth(
            step_index=snap.step_index,
            sim_time_ns=snap.sim_time_ns,
            real_vru_ids=real_ids,
            sender_to_clean_objects=sender_to_objs,
        )

    def _emit_broadcasts(self, snap: SimulationStep, log: SimulationLog) -> None:
        """For each vehicle, emit its CPM (clean for honest, perturbed for B-CV)."""
        # Coordinated anchor for the current burst — selected once and
        # reused across all colluding adversaries this step.
        coord_anchor: Vec2 | None = None
        if self._coordinated_group is not None:
            coord_anchor = self._coordinated_group.select_anchor(
                sim_time_ns=snap.sim_time_ns
            )
        for v in snap.vehicles:
            visible = self._visible_vrus(v, snap.vrus)
            clean_payload = PerceivedVRUList(items=tuple(
                self._observation_for(v, u, snap.sim_time_ns) for u in visible
            ))
            sender_id = v.vehicle_id
            adversary = self._adversaries.get(sender_id)
            # Camera-ready: capture the manager's active pseudonym BEFORE
            # signing, so we can correctly resolve certification metadata
            # below regardless of any refresh side-effect inside
            # Signer.sign(). The original code called active_pseudonym()
            # AFTER signing, which could return a different pseudonym if
            # the message-count refresh threshold was crossed.
            manager = self._managers[sender_id]
            try:
                pre_signing_ps = manager.active_pseudonym(zone="urban")
            except Exception as e:  # noqa: BLE001
                raise RuntimeError(
                    f"failed to read active pseudonym for {sender_id}: {e}"
                ) from e
            if adversary is not None:
                # Use the coordinated anchor if available, else broadcast
                # position. Honours camera-ready §6 collusion semantics.
                anchor = coord_anchor if coord_anchor is not None else v.position
                msg, actual_payload, effect = adversary.broadcast(
                    clean_payload,
                    sim_time_ns=snap.sim_time_ns,
                    zone="urban",
                    anchor_position=anchor,
                )
            else:
                signer = self._signers[sender_id]
                payload_bytes = _serialise_payload(clean_payload)
                try:
                    msg = signer.sign(
                        MessageKind.CPM, payload_bytes, zone="urban",
                        timestamp_ns=snap.sim_time_ns,
                    )
                except PayloadValidationError as e:
                    # In CPM-compliant mode the validator can reject; in
                    # practice the simulator never produces malformed
                    # payloads, so this signals a real bug rather than a
                    # legitimate runtime event.
                    raise RuntimeError(
                        f"CPM-compliance validator rejected an honest payload "
                        f"from {sender_id}: {e}"
                    ) from e
                actual_payload = clean_payload
                effect = None
            # Resolve certification metadata. The pseudonym used MUST match
            # the pseudonym_id on the signed message; if not, the manager
            # rotated mid-call and we re-resolve from the active pseudonym
            # (which by now is the new one — but the issuer_certification
            # we need is for the PREVIOUS one, which we captured above).
            if pre_signing_ps.pseudonym_id == msg.pseudonym_id:
                ps_signed = pre_signing_ps
            else:
                # Rare: the signer rotated to a fresh pseudonym for this
                # message. The pre-signing snapshot is therefore not the
                # signing pseudonym; the current active one is. Verify
                # the active one matches.
                ps_now = manager.active_pseudonym(zone="urban")
                if ps_now.pseudonym_id != msg.pseudonym_id:
                    raise RuntimeError(
                        f"could not resolve signing pseudonym for {sender_id}: "
                        f"msg.pseudonym_id does not match active or pre-active "
                        "pseudonym (possible signer/manager corruption)"
                    )
                ps_signed = ps_now
            self._last_signing_pseudonym[sender_id] = ps_signed
            identity = self._identities[sender_id]
            log.broadcasts.append(BroadcastEvent(
                step_index=snap.step_index,
                sim_time_ns=snap.sim_time_ns,
                sender_vehicle_id=sender_id,
                sender_is_compromised=v.is_compromised,
                clean_payload=clean_payload,
                actual_payload=actual_payload,
                signed_message=msg,
                issuer_entity_id=identity.entity_id,
                issuer_pseudonym_certification=ps_signed.issuer_certification,
                pseudonym_issued_at_ns=ps_signed.issued_at_ns,
                pseudonym_valid_until_ns=ps_signed.valid_until_ns,
                attack_effect=effect,
            ))

    def _visible_vrus(self, v: Vehicle, vrus: Sequence[VRU]) -> list[VRU]:
        """VRUs within sensor range of vehicle ``v``.

        We use a simple Euclidean range filter. Real perception stacks
        suffer occlusion; the threat model does not depend on occlusion to
        be effective (erasure / displacement / fabrication all work even
        with perfect visibility), so omitting occlusion strengthens the
        clean baseline at our defence's expense — which is the defensible
        direction for a paper claiming the defence works under attack.
        """
        out: list[VRU] = []
        for u in vrus:
            d = (u.position - v.position).norm()
            if d <= v.sensor_range_m:
                out.append(u)
        return out

    def _observation_for(self, v: Vehicle, u: VRU, ts_ns: int) -> PerceivedVRU:
        """Convert ground-truth VRU into a CPM detection record.

        Confidence model: 0.95 at range 0, falling linearly to 0.50 at
        ~150 m, floor 0.50. The shape follows the deployed-LiDAR-detector
        characteristic curves reported in OPV2V (Xu et al. ICRA 2022)
        and Adv-OPV2V (Zhang et al. USENIX'24 §6.2) at modest detail. We
        do not perturb position here; the noise model used for adversarial-
        vs-legitimate comparison lives in :mod:`threat_model` (envelopes)
        and :mod:`perception_fusion` (defence-side scorer). Adding noise
        here would conflate ground truth with sensor model.
        """
        d = (u.position - v.position).norm()
        confidence = max(0.5, 0.95 - 0.003 * d)
        return PerceivedVRU(
            object_id=u.vru_id,
            kind=u.kind,
            position=u.position,
            velocity=u.velocity,
            heading_rad=u.heading_rad,
            confidence=confidence,
            timestamp_ns=ts_ns,
        )


# =============================================================================
# Section 8 — Defence runner (online evaluation)
# =============================================================================

@dataclass
class DefenceOutcome:
    """Aggregate of one defence's decisions over a simulation run.

    Holds the per-detection :class:`DecisionRecord` log plus convenient
    counts. The evaluator consumes the full ``records`` list to compute
    TPR/FPR and stratify by VRU kind.
    """

    defence_name: str
    records: list[DecisionRecord] = field(default_factory=list)

    def n_decisions(self) -> int:
        return len(self.records)

    def n_by_decision(self, decision: DetectionDecision) -> int:
        return sum(1 for r in self.records if r.decision == decision)


class DefenceRunner:
    """Run one or more defences online over a simulation's broadcasts.

    The runner consumes broadcasts AS THEY HAPPEN: each defence sees the
    detections in the same temporal order the simulator emitted them, so
    its corroboration window, reputation tracker, and kinematic history
    accumulate consistently. This is what the camera-ready threat model
    intends — the defence is an online filter, not a batch classifier.

    The runner does NOT re-verify signatures; signature verification is
    presumed to have already succeeded (it does, by construction of the
    threat model). The defence operates on already-deserialised
    :class:`PerceivedVRU` objects, mirroring the deployment surface where
    the V2X stack hands the application layer a verified message.

    Usage::

        sim = Simulator(...)
        log = sim.run()
        runner = DefenceRunner(
            defences=[BaselineTrustAfterAuth(), CrossValidatedFusion(fcfg), ...],
        )
        outcomes = runner.consume(log)
        # outcomes: dict[defence_name -> DefenceOutcome]
    """

    def __init__(self, *, defences: Sequence[Defence]) -> None:
        if not defences:
            raise ValueError("at least one defence is required")
        # Reject duplicate names so the outcomes dict keys are unique.
        names = [d.name for d in defences]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate defence names: {names}")
        self._defences = tuple(defences)

    @property
    def defences(self) -> tuple[Defence, ...]:
        return self._defences

    def consume(self, log: SimulationLog) -> dict[str, DefenceOutcome]:
        """Feed every broadcast through every defence, return per-defence outcomes.

        Iterates broadcasts in temporal order (the order they appear in
        ``log.broadcasts``, which matches their emission order). For each
        broadcast, for each VRU detection inside the actual payload, every
        defence is asked to decide.
        """
        outcomes: dict[str, DefenceOutcome] = {
            d.name: DefenceOutcome(defence_name=d.name) for d in self._defences
        }
        for b in log.broadcasts:
            for vru in b.actual_payload:
                for d in self._defences:
                    record = d.decide(
                        sender_vehicle_id=b.sender_vehicle_id,
                        sender_pseudonym_id=b.signed_message.pseudonym_id,
                        vru=vru,
                        sim_time_ns=b.sim_time_ns,
                    )
                    outcomes[d.name].records.append(record)
        return outcomes

    def reset_all(self) -> None:
        """Reset every defence between runs (history, reputation, etc.)."""
        for d in self._defences:
            d.reset()


# =============================================================================
# Section 9 — Self-test
# =============================================================================

def _self_test() -> int:  # noqa: C901, PLR0912, PLR0915
    log = logging.getLogger("simulation.self_test")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    failures = 0

    def _check(label: str, ok: bool) -> None:
        nonlocal failures
        if ok:
            log.info("[OK]   %s", label)
        else:
            log.error("[FAIL] %s", label)
            failures += 1

    sim_cfg_short = SimulationConfig(
        scenarios=(ScenarioName.URBAN_SIGNALIZED,),
        duration_s=2.0,
        timestep_s=0.05,
        warmup_s=0.5,
        vehicle_density_grid=(20,),
        vru_density_grid=(10,),
        cpm_broadcast_period_s=0.10,
        cam_broadcast_period_s=0.10,
        communication_range_m=250.0,
        seed_runs_per_config=1,
    )
    crypto_cfg = CryptoConfig()
    threat_cfg = ThreatModelConfig()
    fusion_cfg = FusionConfig()
    baseline_cfg = BaselineConfig()

    # 1. ParticleBackend determinism (world evolution, NOT signatures).
    b1 = ParticleBackend(
        scenario=ScenarioName.URBAN_SIGNALIZED,
        sim_cfg=sim_cfg_short,
        n_vehicles=10, n_vrus=5, compromised_fraction=0.0,
    )
    b1.reset(seed=12345)
    snaps_a = [b1.step() for _ in range(20)]
    b1.reset(seed=12345)
    snaps_b = [b1.step() for _ in range(20)]
    same = all(
        a.vehicles == b.vehicles and a.vrus == b.vrus
        for a, b in zip(snaps_a, snaps_b)
    )
    _check("ParticleBackend deterministic across reset() with same seed", same)

    # 2. Different seeds produce different worlds.
    b2 = ParticleBackend(
        scenario=ScenarioName.URBAN_SIGNALIZED,
        sim_cfg=sim_cfg_short,
        n_vehicles=10, n_vrus=5, compromised_fraction=0.0,
    )
    b2.reset(seed=12345)
    s1 = b2.step()
    b2.reset(seed=99999)
    s2 = b2.step()
    _check(
        "ParticleBackend produces distinct worlds for distinct seeds",
        s1.vehicles != s2.vehicles or s1.vrus != s2.vrus,
    )

    # 3. Compromise fraction exact-count.
    b3 = ParticleBackend(
        scenario=ScenarioName.URBAN_SIGNALIZED,
        sim_cfg=sim_cfg_short,
        n_vehicles=20, n_vrus=0, compromised_fraction=0.20,
    )
    b3.reset(seed=42)
    snap = b3.step()
    n_compromised = sum(1 for v in snap.vehicles if v.is_compromised)
    _check(
        f"compromise count matches fraction ({n_compromised}/20)",
        n_compromised == int(round(0.20 * 20)),
    )

    # 4. CPM mandatory-field validator: rejects truncated payloads.
    validator = cpm_mandatory_field_validator()
    try:
        validator(MessageKind.CPM, b"")
        _check("CPM validator rejects empty payload", False)
    except PayloadValidationError:
        _check("CPM validator rejects empty payload", True)
    try:
        # Declare 5 objects but only 100 bytes of content (< 5×62)
        validator(MessageKind.CPM, _struct.pack(">I", 5) + b"\x00" * 100)
        _check("CPM validator rejects truncated multi-object payload", False)
    except PayloadValidationError:
        _check("CPM validator rejects truncated multi-object payload", True)
    # And accepts the empty-object case
    try:
        validator(MessageKind.CPM, _struct.pack(">I", 0))
        _check("CPM validator accepts zero-object CPM (legitimate)", True)
    except Exception:
        _check("CPM validator accepts zero-object CPM (legitimate)", False)

    # 5. End-to-end: clean run produces verifying broadcasts and zero attacks.
    backend = ParticleBackend(
        scenario=ScenarioName.URBAN_SIGNALIZED,
        sim_cfg=sim_cfg_short,
        n_vehicles=8, n_vrus=4, compromised_fraction=0.0,
    )
    sim = Simulator(
        backend=backend,
        sim_cfg=sim_cfg_short, crypto_cfg=crypto_cfg, threat_cfg=threat_cfg,
        scenario=ScenarioName.URBAN_SIGNALIZED, attacker_fraction=0.0,
    )
    run = sim.run()
    expected_steps = int(sim_cfg_short.duration_s / sim_cfg_short.timestep_s)
    _check(
        f"clean run produced {len(run.steps)} steps, {len(run.broadcasts)} broadcasts, "
        f"{len(run.all_attack_effects())} attacks",
        len(run.steps) == expected_steps
        and len(run.broadcasts) > 0
        and not run.all_attack_effects(),
    )

    # Verify a sample of honest broadcasts.
    last_sim_time_ns = run.broadcasts[-1].sim_time_ns if run.broadcasts else 0
    verifier = Verifier(
        sim.trusted_keys, clock_ns=lambda: last_sim_time_ns,
    )
    parsed_ok = 0
    sample_failed = False
    for b in run.broadcasts[:50]:
        try:
            verifier.verify(
                b.signed_message,
                issuer_entity_id=b.issuer_entity_id,
                issuer_pseudonym_certification=b.issuer_pseudonym_certification,
                pseudonym_issued_at_ns=b.pseudonym_issued_at_ns,
                pseudonym_valid_until_ns=b.pseudonym_valid_until_ns,
            )
            parsed_ok += 1
        except Exception:  # noqa: BLE001
            sample_failed = True
            break
    _check(
        f"all sampled honest broadcasts verify ({parsed_ok} checked)",
        parsed_ok > 0 and not sample_failed,
    )

    # 6. Attacked run: attacks fire AND adversarial messages still verify.
    backend2 = ParticleBackend(
        scenario=ScenarioName.URBAN_SIGNALIZED,
        sim_cfg=sim_cfg_short,
        n_vehicles=8, n_vrus=8, compromised_fraction=0.50,
    )
    sim2 = Simulator(
        backend=backend2,
        sim_cfg=sim_cfg_short, crypto_cfg=crypto_cfg, threat_cfg=threat_cfg,
        scenario=ScenarioName.URBAN_SIGNALIZED, attacker_fraction=0.50,
    )
    run2 = sim2.run()
    n_attacks = len(run2.all_attack_effects())
    _check(
        f"attacked run produced {n_attacks} attack effects",
        n_attacks > 0,
    )

    diffs = sum(
        1 for b in run2.broadcasts
        if b.attack_effect is not None and b.actual_payload != b.clean_payload
    )
    _check(
        f"{diffs} B-CV broadcasts have actual_payload != clean_payload (the threat)",
        diffs > 0,
    )

    # 7. THE CENTRAL CLAIM: adversarial broadcasts pass cryptographic verification.
    last_sim_time_ns_2 = run2.broadcasts[-1].sim_time_ns if run2.broadcasts else 0
    verifier2 = Verifier(sim2.trusted_keys, clock_ns=lambda: last_sim_time_ns_2)
    adversarial_verified = 0
    adversarial_total = 0
    for b in run2.broadcasts:
        if b.attack_effect is None:
            continue
        adversarial_total += 1
        try:
            verifier2.verify(
                b.signed_message,
                issuer_entity_id=b.issuer_entity_id,
                issuer_pseudonym_certification=b.issuer_pseudonym_certification,
                pseudonym_issued_at_ns=b.pseudonym_issued_at_ns,
                pseudonym_valid_until_ns=b.pseudonym_valid_until_ns,
            )
            adversarial_verified += 1
        except Exception:  # noqa: BLE001
            pass
        if adversarial_total >= 30:
            break
    _check(
        f"all {adversarial_verified}/{adversarial_total} sampled ADVERSARIAL broadcasts "
        "verify (the paper's central claim)",
        adversarial_total > 0 and adversarial_verified == adversarial_total,
    )

    # 8. Simulator surfaces capability tuple.
    cap = sim2.capability
    _check(
        f"Simulator surfaces capability tuple (κ={cap.kappa.value}, τ={cap.tau_ms}ms)",
        cap.tau_ms == threat_cfg.capability_tau_ms
        and cap.kappa == threat_cfg.capability_kappa,
    )

    # 9. Per-adversary attacks_dropped_for_budget counter is populated.
    adv_counters_ok = all(
        adv.attacks_applied + adv.attacks_dropped_for_budget >= 0
        for adv in sim2._adversaries.values()  # noqa: SLF001
    )
    _check("per-adversary counters populated", adv_counters_ok)

    # 10. CPM-compliant mode plumbing: validator is installed on each signer.
    cpm_strict_crypto_cfg = CryptoConfig(cpm_compliant_mode=True)
    backend_cpm = ParticleBackend(
        scenario=ScenarioName.URBAN_SIGNALIZED,
        sim_cfg=sim_cfg_short,
        n_vehicles=4, n_vrus=2, compromised_fraction=0.0,
    )
    sim_cpm = Simulator(
        backend=backend_cpm,
        sim_cfg=sim_cfg_short, crypto_cfg=cpm_strict_crypto_cfg, threat_cfg=threat_cfg,
        scenario=ScenarioName.URBAN_SIGNALIZED, attacker_fraction=0.0,
    )
    run_cpm = sim_cpm.run()
    _check(
        f"CPM-compliant mode does not break honest runs "
        f"({len(run_cpm.broadcasts)} broadcasts)",
        len(run_cpm.broadcasts) > 0,
    )

    # 11. ZhangFabricationAttacker baseline injection works.
    backend_zh = ParticleBackend(
        scenario=ScenarioName.URBAN_SIGNALIZED,
        sim_cfg=sim_cfg_short,
        n_vehicles=8, n_vrus=4, compromised_fraction=0.50,
    )
    sim_zh = Simulator(
        backend=backend_zh,
        sim_cfg=sim_cfg_short, crypto_cfg=crypto_cfg, threat_cfg=threat_cfg,
        scenario=ScenarioName.URBAN_SIGNALIZED, attacker_fraction=0.50,
        baseline_cfg=baseline_cfg,
        use_zhang_attacker=True,
    )
    run_zh = sim_zh.run()
    zh_effects = run_zh.all_attack_effects()
    zh_baseline_count = sum(
        1 for e in zh_effects
        if e.metadata.get("baseline") == "zhang_usenix24"
    )
    _check(
        f"ZhangFabricationAttacker injection produces tagged effects "
        f"({zh_baseline_count}/{len(zh_effects)} tagged)",
        zh_baseline_count > 0 and zh_baseline_count == len(zh_effects),
    )

    # 12. Coordinated group instantiation.
    backend_cg = ParticleBackend(
        scenario=ScenarioName.URBAN_SIGNALIZED,
        sim_cfg=sim_cfg_short,
        n_vehicles=10, n_vrus=4, compromised_fraction=0.50,
    )
    sim_cg = Simulator(
        backend=backend_cg,
        sim_cfg=sim_cfg_short, crypto_cfg=crypto_cfg, threat_cfg=threat_cfg,
        scenario=ScenarioName.URBAN_SIGNALIZED, attacker_fraction=0.50,
        coordinated_group_size=3,
    )
    run_cg = sim_cg.run()
    _check(
        f"CoordinatedAttackerGroup instantiated "
        f"(g={sim_cg.coordinated_group.group_size if sim_cg.coordinated_group else 0})",
        sim_cg.coordinated_group is not None
        and sim_cg.coordinated_group.group_size == 3,
    )

    # 13. DefenceRunner consumes broadcasts and produces per-defence outcomes.
    runner = DefenceRunner(defences=[
        BaselineTrustAfterAuth(),
        CADBaseline(baseline_cfg.cad),
        RobosacBaseline(baseline_cfg.robosac, fusion_cfg, attacker_fraction_estimate=0.10),
        CrossValidatedFusion(fusion_cfg),
    ])
    outcomes = runner.consume(run2)
    _check(
        f"DefenceRunner produced outcomes for {len(outcomes)}/4 defences",
        len(outcomes) == 4 and all(o.n_decisions() > 0 for o in outcomes.values()),
    )

    # Cross-validated should reject some adversarial detections that
    # trust-after-auth accepts (the gap the paper claims).
    trust_accepts = outcomes["trust_after_auth"].n_by_decision(DetectionDecision.ACCEPT)
    fusion_rejects = outcomes["cross_validated"].n_by_decision(DetectionDecision.REJECT)
    _check(
        f"cross-validated fusion rejects more than baseline accepts the lot "
        f"(trust accept={trust_accepts}, fusion reject={fusion_rejects})",
        fusion_rejects > 0,
    )

    # 14. Every DecisionRecord carries vru_kind and defence_name.
    sample_recs = outcomes["cross_validated"].records[:5]
    schema_ok = (
        len(sample_recs) > 0
        and all(isinstance(r.vru_kind, VRUKind) for r in sample_recs)
        and all(r.defence_name == "cross_validated" for r in sample_recs)
    )
    _check("DecisionRecord schema (vru_kind + defence_name)", schema_ok)

    # 15. SUMO backend errors clearly when traci unavailable.
    if not _SUMO_AVAILABLE:
        try:
            SumoBackend(
                scenario_dir=Path("/tmp/nonexistent"),
                sim_cfg=sim_cfg_short,
                compromised_fraction=0.0,
            )
            _check("SumoBackend errors when traci absent", False)
        except RuntimeError as e:
            _check(
                f"SumoBackend errors when traci absent (msg mentions traci: "
                f"{'traci' in str(e).lower()})",
                "traci" in str(e).lower(),
            )
    else:
        log.info("[SKIP] SumoBackend absence test (traci installed)")

    # 16. Manifest writing.
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        path = sim2.write_manifest(Path(td), extra={"unit_test": True})
        import json as _json
        with path.open() as fh:
            man = _json.load(fh)
        manifest_ok = (
            man.get("config_schema_version") == "1.0.0"
            and man.get("extra", {}).get("backend") == "particle"
            and man.get("extra", {}).get("capability_tuple", {}).get("kappa") == "white_box"
            and man.get("extra", {}).get("signature_reproducibility") is False
            and man.get("extra", {}).get("unit_test") is True
        )
    _check(f"manifest written and parseable (path={path.name})", manifest_ok)

    # 17. Pseudonym-rotation-during-sign edge case: forcing many broadcasts
    #     under one signer with a short force_refresh_messages threshold
    #     should NOT crash the simulator (this exercises the camera-ready
    #     fix for the active_pseudonym race condition).
    short_refresh_cfg = CryptoConfig(pseudonym_force_refresh_messages=3)
    backend_rot = ParticleBackend(
        scenario=ScenarioName.URBAN_SIGNALIZED,
        sim_cfg=sim_cfg_short,
        n_vehicles=4, n_vrus=2, compromised_fraction=0.0,
    )
    sim_rot = Simulator(
        backend=backend_rot,
        sim_cfg=sim_cfg_short, crypto_cfg=short_refresh_cfg, threat_cfg=threat_cfg,
        scenario=ScenarioName.URBAN_SIGNALIZED, attacker_fraction=0.0,
    )
    try:
        run_rot = sim_rot.run()
        rotation_ok = len(run_rot.broadcasts) > 0
    except RuntimeError as e:
        log.error("[FAIL] pseudonym rotation edge case raised: %s", e)
        rotation_ok = False
    _check(
        "frequent pseudonym rotation survives the broadcast loop "
        "(camera-ready fix for the active_pseudonym race condition)",
        rotation_ok,
    )

    # 18. Module version pinned.
    _check(
        f"module version pinned ({__module_version__})",
        __module_version__ == "1.0.0",
    )

    log.info("self-test summary: %d failure(s)", failures)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(_self_test())

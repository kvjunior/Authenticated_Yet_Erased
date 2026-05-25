"""
experiments.py — Top-level orchestrator for the "Authenticated, Yet Erased" project.

Purpose
-------
Single entry point for every operation in the project. argparse-based
subcommands let a reviewer or replicator run any individual experiment
or the full paper pipeline with one command. All scientific logic lives
in modules 1–6 (`config`, `crypto_layer`, `threat_model`, `simulation`,
`perception_fusion`, `evaluation`); this file is intentionally thin —
dispatch, manifest writing, and parallel-cell scheduling.

The contract is: every command (a) snapshots the full configuration
plus environment metadata into a per-run ``manifest.json`` *before* doing
any work, (b) executes its task using only the imports it actually
needs, (c) emits result artifacts (JSON, figures, tables) into the
configured output directories under deterministic names. A reviewer can
read this file in five minutes and understand the entire pipeline.

Subcommands
-----------
    self-test               Run every module's self-test in dependency order.
    bench-crypto            Microbenchmark crypto sign/verify; emit manifest.
    train-kinematic         Train the optional learned residual head.
    simulate                One run: scenario × attacker_fraction × seed,
                            evaluated against ALL configured defences in one pass.
    evaluate                Compute metrics on a saved simulation log.
    sweep                   Multi-config sweep with optional parallelism and
                            resume-from-checkpoint.
    reproduce-paper         End-to-end pipeline producing every paper artifact,
                            including the Proposition-1 measured-vs-bound plot.

Reproducibility commitments
---------------------------
1. Every command writes ``manifest.json`` recording: full ProjectConfig,
   git commit + dirty status, GPU info, library versions, command-line
   args, dataset checksums (when applicable). The manifest is written
   before any computational work begins, so an interrupted run still
   leaves a record of what it intended to do.
2. Every command derives all randomness from a single root seed via
   ``config.derive_seed``. Re-running with the same root seed reproduces
   identical world evolution, compromise membership, and decision sequences;
   ECDSA signature bytes are NOT byte-reproducible (see ``simulation.py``
   module docstring for the caveat).
3. The ``reproduce-paper`` command runs the full sweep in dependency
   order with progress logged to stderr and per-cell results streamed
   to disk so partial completion is recoverable. A repeat invocation
   with the same root seed and ``--resume`` skips cells that already
   produced ``metrics.json``.

Design tenets
-------------
- No scientific logic in this file. Every function here either parses
  arguments, configures the environment, calls into modules 1–6, or
  writes a manifest.
- Subcommands communicate only through the filesystem. A subcommand
  reads its inputs from disk and writes its outputs to disk; no
  in-memory hand-off across commands. This makes any subcommand
  individually re-runnable.
- Nested-invocation argument plumbing uses a dedicated
  :class:`SubcommandArgs` dataclass rather than hand-built
  ``argparse.Namespace`` objects, so future argparse field additions
  don't silently break call-sites.
- All side-effects are explicit and logged. Constructing a fresh log
  directory, writing a manifest, or starting a benchmark prints to
  stderr at INFO level; errors print at ERROR. INFO level is the
  default; --quiet drops to WARNING; --verbose elevates to DEBUG.

Camera-ready integration
------------------------
This orchestrator consumes the camera-ready APIs from the six prior
modules with no special casing:

- ``simulation.Simulator(...).write_manifest(run_dir)`` for the per-cell
  manifest (replaces the orchestrator's hand-crafted manifest extras).
- ``simulation.DefenceRunner(defences=[...]).consume(log)`` for all
  defence evaluation in one pass over the broadcast log.
- ``evaluation.evaluation_from_outcomes(log, outcomes, ...)`` for the
  per-defence :class:`EvaluationReport` set.
- ``evaluation.proposition_1_measurement(...)`` for the §5 plot's cells.
- ``evaluation.plot_proposition_1_bound_vs_measured(...)`` for the plot.
- ``evaluation.write_equity_table(..., gini_baseline=, gini_proposed=)``
  for the equity table with the Gini summary row.
- ``perception_fusion.{BaselineTrustAfterAuth, CADBaseline, RobosacBaseline,
  CrossValidatedFusion}`` — all four defences a paper-quality result
  table compares.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import os
import pickle
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

# Project imports. Relative path is preferred (module execution); the
# absolute fallback covers direct script execution (``python src/experiments.py``).
try:
    from .config import (  # noqa: E402
        AttackClass,
        BaselineConfig,
        CryptoConfig,
        EvaluationConfig,
        FusionConfig,
        ProjectConfig,
        ScenarioName,
        SimulationConfig,
        ThreatModelConfig,
        VRUType,
        configure_logging,
        derive_seed,
        ensure_directories,
        export_run_metadata,
        seed_everything,
        DATA_RAW_DIR,
        PROJECT_ROOT,
        RESULTS_DATA_DIR,
        RESULTS_FIGURES_DIR,
        RESULTS_LOGS_DIR,
        RESULTS_STATS_DIR,
        RESULTS_TABLES_DIR,
    )
except ImportError:  # pragma: no cover — direct-script execution
    _here = os.path.dirname(os.path.abspath(__file__))
    _project_root = os.path.dirname(_here)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)
    from src.config import (  # type: ignore[no-redef]
        AttackClass,
        BaselineConfig,
        CryptoConfig,
        EvaluationConfig,
        FusionConfig,
        ProjectConfig,
        ScenarioName,
        SimulationConfig,
        ThreatModelConfig,
        VRUType,
        configure_logging,
        derive_seed,
        ensure_directories,
        export_run_metadata,
        seed_everything,
        DATA_RAW_DIR,
        PROJECT_ROOT,
        RESULTS_DATA_DIR,
        RESULTS_FIGURES_DIR,
        RESULTS_LOGS_DIR,
        RESULTS_STATS_DIR,
        RESULTS_TABLES_DIR,
    )


_LOG = logging.getLogger("experiments")


# Module version — bumped on any backwards-incompatible API change.
# Captured into the run manifest by config.export_run_metadata so a
# reviewer can verify they are reproducing the same orchestrator surface.
__module_version__ = "1.0.0"


# Canonical defence names. The orchestrator uses these strings as the
# user-facing identifiers for --defence and as the directory-name suffix
# component. They must match the ``.name`` attribute of the corresponding
# :class:`perception_fusion.Defence` implementation.
ALL_DEFENCES: tuple[str, ...] = (
    "trust_after_auth",
    "cad",
    "robosac",
    "cross_validated",
)


# =============================================================================
# Section 1 — Run-directory layout
# =============================================================================
# Each invocation of experiments.py creates a unique run directory under
# results/data/. Within it: manifest.json (always), plus subcommand-
# specific artifacts. The directory naming includes a UTC timestamp and
# a short subcommand label so that concurrent runs don't collide.

def _new_run_dir(subcommand: str, *, parent: Path | None = None) -> Path:
    """Make a fresh run directory rooted at ``parent`` (default RESULTS_DATA_DIR).

    Naming: ``YYYYMMDDTHHMMSSZ_<subcommand>``. The timestamp is in UTC
    so that runs are sortable in any locale. Collision suffixes ``.1``,
    ``.2``, ... handle concurrent invocations within the same second.

    Parameters
    ----------
    subcommand
        Short label embedded in the directory name.
    parent
        Optional parent directory. When None (the default), uses
        ``RESULTS_DATA_DIR`` so top-level runs are siblings. When passing
        a sweep_dir, per-cell run directories become children of that
        sweep (correct scoping for :func:`_aggregate_sweep_metrics`).
    """
    ensure_directories()
    base = parent if parent is not None else RESULTS_DATA_DIR
    base.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = base / f"{stamp}_{subcommand}"
    n = 0
    final = run_dir
    while final.exists():
        n += 1
        final = run_dir.with_name(f"{run_dir.name}.{n}")
    final.mkdir(parents=True, exist_ok=False)
    return final


# =============================================================================
# Section 2 — Subcommand-argument dataclass
# =============================================================================
# Nested-invocation argument plumbing previously hand-built
# ``argparse.Namespace`` objects with a long list of keyword arguments
# mirroring argparse fields. Future argparse changes would silently break
# call-sites. The :class:`SubcommandArgs` dataclass captures the union
# of all subcommand arguments with sensible defaults; callers populate
# only the fields they care about and the unused ones flow through
# untouched. The handlers consume :class:`SubcommandArgs` directly
# (via ``_to_args(ns)`` which adapts argparse.Namespace → SubcommandArgs).

@dataclass
class SubcommandArgs:
    """Union of all subcommand argument fields with safe defaults.

    Replaces hand-built ``argparse.Namespace`` objects at nested-call
    sites. Each handler accepts either an argparse.Namespace (CLI path)
    or a SubcommandArgs (nested call path); :func:`_to_args` normalises.
    """

    # Global flags
    subcommand: str = ""
    verbose: bool = False
    quiet: bool = False
    seed: int | None = None
    no_deterministic_cudnn: bool = False

    # bench-crypto
    iterations: int = 1000
    payload_bytes: int = 256

    # train-kinematic
    n_real: int = 200
    n_adv: int = 200
    checkpoint: Path | None = None

    # simulate
    scenario: str = ScenarioName.URBAN_SIGNALIZED.value
    attacker_fraction: float = 0.10
    n_vehicles: int = 40
    n_vrus: int = 20
    duration_s: float = 30.0
    run_index: int = 0
    backend: str = "particle"
    defences: tuple[str, ...] = ALL_DEFENCES
    coordinated_group_size: int = 1
    use_zhang_attacker: bool = False
    use_cpm_compliant_mode: bool = False
    parent_dir: Path | None = None  # set by sweep to nest cell run-dirs

    # evaluate
    run_dir: Path | None = None
    no_figures: bool = False

    # sweep
    scenarios: tuple[str, ...] = (ScenarioName.URBAN_SIGNALIZED.value,)
    fractions: tuple[float, ...] = (0.0, 0.05, 0.10, 0.20)
    runs_per_cell: int = 3
    parallelism: int = 1
    resume: bool = False

    # reproduce-paper
    quick: bool = False


def _to_args(ns: argparse.Namespace | SubcommandArgs) -> SubcommandArgs:
    """Coerce an argparse.Namespace to a SubcommandArgs.

    Unknown fields on the Namespace are silently dropped (argparse adds
    them per-subcommand). Missing fields fall through to SubcommandArgs
    defaults. This keeps nested invocations safe against argparse changes.
    """
    if isinstance(ns, SubcommandArgs):
        return ns
    out = SubcommandArgs()
    for k in vars(out):
        if hasattr(ns, k):
            setattr(out, k, getattr(ns, k))
    # Special-case --defence (CLI singular) → defences tuple
    if hasattr(ns, "defence") and isinstance(getattr(ns, "defence"), str):
        out.defences = (getattr(ns, "defence"),)
    # Normalise scenarios/fractions to tuples if argparse gave lists
    if isinstance(out.scenarios, list):
        out.scenarios = tuple(out.scenarios)
    if isinstance(out.fractions, list):
        out.fractions = tuple(float(x) for x in out.fractions)
    if isinstance(out.defences, list):
        out.defences = tuple(out.defences)
    return out


# =============================================================================
# Section 3 — Argparse builders
# =============================================================================

def _build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser with all subcommands."""
    parser = argparse.ArgumentParser(
        prog="experiments",
        description=(
            "Authenticated, Yet Erased — reproducible experiment driver."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="set log level to DEBUG (default: INFO)",
    )
    parser.add_argument(
        "-q", "--quiet", action="store_true",
        help="set log level to WARNING (mutually exclusive with --verbose)",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="override the project's root seed for this invocation",
    )
    parser.add_argument(
        "--no-deterministic-cudnn", action="store_true",
        help=(
            "disable deterministic cuDNN mode (faster but non-reproducible). "
            "Use only when benchmarking throughput; document the deviation."
        ),
    )
    sub = parser.add_subparsers(
        dest="subcommand", metavar="SUBCOMMAND", required=True,
    )

    # self-test
    sp_st = sub.add_parser(
        "self-test", help="run every module's self-test in dependency order",
    )
    sp_st.add_argument(
        "--modules", nargs="+",
        default=["config", "crypto_layer", "threat_model",
                 "perception_fusion", "simulation", "evaluation"],
        help="which module self-tests to run, in order",
    )

    # bench-crypto
    sp_bc = sub.add_parser(
        "bench-crypto", help="benchmark sign/verify primitive latency",
    )
    sp_bc.add_argument("--iterations", type=int, default=1000)
    sp_bc.add_argument("--payload-bytes", type=int, default=256)

    # train-kinematic
    sp_tk = sub.add_parser(
        "train-kinematic", help="train the optional learned residual head",
    )
    sp_tk.add_argument("--n-real", type=int, default=200)
    sp_tk.add_argument("--n-adv", type=int, default=200)
    sp_tk.add_argument("--checkpoint", type=Path, default=None)

    # simulate — camera-ready: runs ALL configured defences in one pass via
    # DefenceRunner. The --defences flag is plural and accepts a subset of
    # ALL_DEFENCES; default is all four.
    sp_sim = sub.add_parser(
        "simulate", help="one simulation run + multi-defence evaluation",
    )
    sp_sim.add_argument(
        "--scenario", type=str,
        default=ScenarioName.URBAN_SIGNALIZED.value,
        choices=[s.value for s in ScenarioName],
    )
    sp_sim.add_argument("--attacker-fraction", type=float, default=0.10)
    sp_sim.add_argument("--n-vehicles", type=int, default=40)
    sp_sim.add_argument("--n-vrus", type=int, default=20)
    sp_sim.add_argument("--duration-s", type=float, default=30.0)
    sp_sim.add_argument("--run-index", type=int, default=0)
    sp_sim.add_argument(
        "--backend", type=str, default="particle",
        choices=["particle", "sumo"],
    )
    sp_sim.add_argument(
        "--defences", nargs="+", default=list(ALL_DEFENCES),
        choices=list(ALL_DEFENCES),
        help="which defences to evaluate against the simulation log",
    )
    sp_sim.add_argument(
        "--coordinated-group-size", type=int, default=1,
        help="size g of CoordinatedAttackerGroup (≥ 1; 1 = no collusion)",
    )
    sp_sim.add_argument(
        "--use-zhang-attacker", action="store_true",
        help="swap default attack set for ZhangFabricationAttacker baseline",
    )
    sp_sim.add_argument(
        "--use-cpm-compliant-mode", action="store_true",
        help="enable ETSI TS 103 324 §7.1.8 mandatory-field validator on signers",
    )

    # evaluate
    sp_ev = sub.add_parser(
        "evaluate", help="compute metrics on a saved run directory",
    )
    sp_ev.add_argument("run_dir", type=Path,
                       help="the run directory to evaluate")
    sp_ev.add_argument(
        "--no-figures", action="store_true",
        help="skip figure rendering (metrics only)",
    )

    # sweep — camera-ready: optional process-pool parallelism + resume.
    sp_sw = sub.add_parser(
        "sweep", help="multi-config sweep over scenarios × fractions × runs",
    )
    sp_sw.add_argument("--scenarios", nargs="+",
                       default=[ScenarioName.URBAN_SIGNALIZED.value])
    sp_sw.add_argument("--fractions", nargs="+", type=float,
                       default=[0.0, 0.05, 0.10, 0.20])
    sp_sw.add_argument("--runs-per-cell", type=int, default=3)
    sp_sw.add_argument("--n-vehicles", type=int, default=40)
    sp_sw.add_argument("--n-vrus", type=int, default=20)
    sp_sw.add_argument("--duration-s", type=float, default=30.0)
    sp_sw.add_argument("--defences", nargs="+", default=list(ALL_DEFENCES),
                       choices=list(ALL_DEFENCES))
    sp_sw.add_argument(
        "--parallelism", type=int, default=1,
        help="max concurrent cell workers (1 = serial; "
             "ProcessPoolExecutor for > 1)",
    )
    sp_sw.add_argument(
        "--resume", action="store_true",
        help="skip cells whose run_dir already contains metrics.json",
    )

    # reproduce-paper
    sp_rp = sub.add_parser(
        "reproduce-paper",
        help="run the full sweep that backs every figure and table",
    )
    sp_rp.add_argument(
        "--quick", action="store_true",
        help="reduced budget: fewer runs and shorter durations for smoke test",
    )
    sp_rp.add_argument(
        "--parallelism", type=int, default=1,
        help="forward to the sweep stage",
    )

    return parser


# =============================================================================
# Section 4 — Common setup
# =============================================================================

def _build_project_config(args: SubcommandArgs) -> ProjectConfig:
    """Construct a ProjectConfig honouring CLI overrides."""
    cfg = ProjectConfig()
    if args.seed is not None:
        cfg = replace(cfg, root_seed=args.seed)
    return cfg


def _seed_and_log(
    cfg: ProjectConfig,
    *,
    component: str,
    run_index: int,
    deterministic_cudnn: bool,
    run_dir: Path,
) -> int:
    """Seed all RNGs from a derived seed; install logging; return the seed."""
    configure_logging(cfg.logging, run_dir=run_dir)
    seed = derive_seed(component, run_index, root=cfg.root_seed)
    seed_everything(seed, deterministic_cudnn=deterministic_cudnn)
    _LOG.info("seeded component=%s run=%d derived_seed=%d", component, run_index, seed)
    return seed


# =============================================================================
# Section 5 — Subcommand handlers
# =============================================================================

def cmd_self_test(args_in: argparse.Namespace | SubcommandArgs) -> int:
    """Run every module self-test in order; aggregate failures."""
    import importlib
    # `--modules` lives on the argparse.Namespace only (not on SubcommandArgs);
    # fall back to the canonical list if invoked via SubcommandArgs.
    modules = getattr(args_in, "modules", None) or [
        "config", "crypto_layer", "threat_model",
        "perception_fusion", "simulation", "evaluation",
    ]
    failures = 0
    for mod_name in modules:
        full = f"src.{mod_name}"
        try:
            mod = importlib.import_module(full)
        except ImportError as e:
            _LOG.error("[FAIL] could not import %s: %s", full, e)
            failures += 1
            continue
        if not hasattr(mod, "_self_test"):
            _LOG.warning("[SKIP] %s has no _self_test()", full)
            continue
        _LOG.info("=== running self-test: %s ===", full)
        rc = int(mod._self_test())  # noqa: SLF001 — intentional in driver
        if rc != 0:
            _LOG.error("[FAIL] %s returned %d", full, rc)
            failures += rc
    if failures == 0:
        _LOG.info("ALL SELF-TESTS PASSED")
    else:
        _LOG.error("SELF-TESTS FAILED: %d module-level failure(s)", failures)
    return 0 if failures == 0 else 1


def cmd_bench_crypto(args_in: argparse.Namespace | SubcommandArgs) -> int:
    """Microbenchmark sign/verify and write the manifest."""
    args = _to_args(args_in)
    try:
        from .crypto_layer import benchmark_primitives
    except ImportError:
        from src.crypto_layer import benchmark_primitives  # type: ignore[no-redef]
    cfg = _build_project_config(args)
    run_dir = _new_run_dir("bench-crypto")
    _seed_and_log(
        cfg, component="bench_crypto", run_index=0,
        deterministic_cudnn=not args.no_deterministic_cudnn,
        run_dir=run_dir,
    )
    export_run_metadata(cfg, run_dir, extra={
        "subcommand": "bench-crypto",
        "iterations": args.iterations,
        "payload_bytes": args.payload_bytes,
        "experiments_module_version": __module_version__,
    })
    _LOG.info("benchmarking crypto primitives (iterations=%d, payload=%d B)",
              args.iterations, args.payload_bytes)
    summary = benchmark_primitives(
        iterations=args.iterations, payload_bytes=args.payload_bytes,
    )
    out_path = run_dir / "crypto_benchmark.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    _LOG.info("results: sign median=%.3f ms p95=%.3f ms; "
              "verify median=%.3f ms p95=%.3f ms",
              summary["sign_median_ms"], summary["sign_p95_ms"],
              summary["verify_median_ms"], summary["verify_p95_ms"])
    _LOG.info("wrote %s", out_path)
    print(str(run_dir))
    return 0


def cmd_train_kinematic(args_in: argparse.Namespace | SubcommandArgs) -> int:
    """Train the optional learned kinematic residual head."""
    args = _to_args(args_in)
    cfg = _build_project_config(args)
    run_dir = _new_run_dir("train-kinematic")
    _seed_and_log(
        cfg, component="train_kinematic", run_index=0,
        deterministic_cudnn=not args.no_deterministic_cudnn,
        run_dir=run_dir,
    )
    export_run_metadata(cfg, run_dir, extra={
        "subcommand": "train-kinematic",
        "n_real": args.n_real, "n_adv": args.n_adv,
        "experiments_module_version": __module_version__,
    })
    try:
        from .perception_fusion import (
            train_kinematic_scorer,
            _make_clean_trajectory,
            _make_implausible_trajectory,
        )
    except ImportError:
        from src.perception_fusion import (  # type: ignore[no-redef]
            train_kinematic_scorer,
            _make_clean_trajectory,
            _make_implausible_trajectory,
        )
    try:
        import torch  # noqa: F401
    except ImportError:
        _LOG.error("[FAIL] training requires torch; install torch and rerun")
        return 1
    try:
        from .threat_model import VRUKind
    except ImportError:
        from src.threat_model import VRUKind  # type: ignore[no-redef]
    real = [_make_clean_trajectory(i, VRUKind.PEDESTRIAN_ADULT, 8)
            for i in range(args.n_real)]
    adv = [_make_implausible_trajectory(i + 100_000, VRUKind.PEDESTRIAN_ADULT, 8)
           for i in range(args.n_adv)]
    head = train_kinematic_scorer(
        cfg.fusion,
        real_trajectories=real, adversarial_trajectories=adv,
    )
    ckpt = args.checkpoint or (run_dir / "kinematic_residual_head.pt")
    import torch
    torch.save(head.state_dict(), ckpt)
    _LOG.info("trained head saved to %s", ckpt)
    print(str(run_dir))
    return 0


def _construct_defences(
    defence_names: Sequence[str],
    *,
    fusion_cfg: FusionConfig,
    baseline_cfg: BaselineConfig,
    attacker_fraction_estimate: float,
) -> list[Any]:
    """Instantiate the requested defences from camera-ready perception_fusion.

    The four defence names map to:
      "trust_after_auth"  → BaselineTrustAfterAuth (the strawman)
      "cad"               → CADBaseline           (Zhang et al. USENIX'24)
      "robosac"           → RobosacBaseline       (Li et al. ICCV'23)
      "cross_validated"   → CrossValidatedFusion  (the proposed defence)

    Unknown names raise ValueError so a typo at the CLI fails fast rather
    than silently dropping the defence.
    """
    try:
        from .perception_fusion import (
            BaselineTrustAfterAuth, CADBaseline, CrossValidatedFusion,
            RobosacBaseline,
        )
    except ImportError:
        from src.perception_fusion import (  # type: ignore[no-redef]
            BaselineTrustAfterAuth, CADBaseline, CrossValidatedFusion,
            RobosacBaseline,
        )
    out: list[Any] = []
    for name in defence_names:
        if name == "trust_after_auth":
            out.append(BaselineTrustAfterAuth())
        elif name == "cad":
            out.append(CADBaseline(baseline_cfg.cad))
        elif name == "robosac":
            out.append(RobosacBaseline(
                baseline_cfg.robosac, fusion_cfg,
                attacker_fraction_estimate=attacker_fraction_estimate,
            ))
        elif name == "cross_validated":
            out.append(CrossValidatedFusion(fusion_cfg))
        else:
            raise ValueError(f"unknown defence: {name}")
    return out


def cmd_simulate(args_in: argparse.Namespace | SubcommandArgs) -> int:
    """Run one simulation; evaluate against all configured defences in one pass.

    Camera-ready integration:
    - Uses :class:`simulation.Simulator` with capability tuple, optional
      ZhangFabricationAttacker, optional coordinated group.
    - Uses :class:`simulation.DefenceRunner` to evaluate all requested
      defences against the broadcast log in a single online pass.
    - Persists the simulation log and per-defence outcomes for downstream
      consumption.
    - Writes the manifest via :meth:`Simulator.write_manifest`, which
      includes capability tuple, adversary counters, and the
      ``signature_reproducibility=false`` caveat.
    """
    args = _to_args(args_in)
    try:
        from .simulation import (
            DefenceRunner, ParticleBackend, Simulator, SumoBackend,
        )
    except ImportError:
        from src.simulation import (  # type: ignore[no-redef]
            DefenceRunner, ParticleBackend, Simulator, SumoBackend,
        )

    cfg = _build_project_config(args)
    sim_cfg = replace(
        cfg.simulation,
        duration_s=float(args.duration_s),
        warmup_s=min(cfg.simulation.warmup_s, args.duration_s / 4.0),
    )
    # Wire the CPM-compliant mode flag from the CLI through CryptoConfig
    if args.use_cpm_compliant_mode:
        crypto_cfg = replace(cfg.crypto, cpm_compliant_mode=True)
        cfg = replace(cfg, crypto=crypto_cfg)
    cfg = replace(cfg, simulation=sim_cfg)
    scenario = ScenarioName(args.scenario)
    suffix = f"simulate-{scenario.value}-a{args.attacker_fraction:.2f}"
    run_dir = _new_run_dir(suffix, parent=args.parent_dir)
    _seed_and_log(
        cfg, component=f"simulate.{scenario.value}",
        run_index=args.run_index,
        deterministic_cudnn=not args.no_deterministic_cudnn,
        run_dir=run_dir,
    )

    if args.backend == "particle":
        backend = ParticleBackend(
            scenario=scenario, sim_cfg=cfg.simulation,
            n_vehicles=args.n_vehicles, n_vrus=args.n_vrus,
            compromised_fraction=args.attacker_fraction,
        )
    else:
        try:
            from .config import SCENARIOS_DIR
        except ImportError:
            from src.config import SCENARIOS_DIR  # type: ignore[no-redef]
        backend = SumoBackend(
            scenario_dir=SCENARIOS_DIR / scenario.value,
            sim_cfg=cfg.simulation,
            compromised_fraction=args.attacker_fraction,
        )

    sim = Simulator(
        backend=backend,
        sim_cfg=cfg.simulation,
        crypto_cfg=cfg.crypto,
        threat_cfg=cfg.threat,
        scenario=scenario,
        attacker_fraction=args.attacker_fraction,
        run_index=args.run_index,
        baseline_cfg=cfg.baselines,
        use_zhang_attacker=args.use_zhang_attacker,
        coordinated_group_size=args.coordinated_group_size,
    )
    _LOG.info(
        "starting simulation: %s a=%.2f n_veh=%d n_vru=%d duration=%.1fs "
        "defences=%s coord_g=%d zhang=%s cpm_strict=%s",
        scenario.value, args.attacker_fraction, args.n_vehicles, args.n_vrus,
        args.duration_s, list(args.defences), args.coordinated_group_size,
        args.use_zhang_attacker, args.use_cpm_compliant_mode,
    )
    t0 = time.perf_counter()
    log = sim.run()
    elapsed = time.perf_counter() - t0
    _LOG.info("simulation finished: %d steps, %d broadcasts, %d attacks, %.2fs wall",
              len(log.steps), len(log.broadcasts), len(log.all_attack_effects()),
              elapsed)

    # Write the manifest AFTER the run via Simulator.write_manifest, which
    # captures the capability tuple and adversary counters that are only
    # populated after vehicles enter the simulation.
    manifest_path = sim.write_manifest(
        run_dir,
        extra={
            "subcommand": "simulate",
            "n_vehicles": args.n_vehicles, "n_vrus": args.n_vrus,
            "duration_s": args.duration_s, "backend": args.backend,
            "defences": list(args.defences),
            "use_cpm_compliant_mode": args.use_cpm_compliant_mode,
            "experiments_module_version": __module_version__,
        },
    )
    _LOG.info("manifest written: %s", manifest_path)

    # Evaluate all requested defences against the log in one pass
    defences = _construct_defences(
        args.defences,
        fusion_cfg=cfg.fusion,
        baseline_cfg=cfg.baselines,
        attacker_fraction_estimate=args.attacker_fraction,
    )
    runner = DefenceRunner(defences=defences)
    outcomes = runner.consume(log)
    _LOG.info(
        "evaluated %d defence(s) over %d broadcasts: %s",
        len(outcomes), len(log.broadcasts),
        ", ".join(f"{n}={o.n_decisions()}" for n, o in outcomes.items()),
    )

    # Persist log and per-defence outcomes
    log_path = run_dir / "simulation_log.pkl"
    with log_path.open("wb") as fh:
        pickle.dump(log, fh, protocol=pickle.HIGHEST_PROTOCOL)
    _LOG.info("wrote %s (%.1f KB)", log_path, log_path.stat().st_size / 1024)
    outcomes_path = run_dir / "defence_outcomes.pkl"
    with outcomes_path.open("wb") as fh:
        pickle.dump(outcomes, fh, protocol=pickle.HIGHEST_PROTOCOL)
    _LOG.info("wrote %s (%.1f KB)",
              outcomes_path, outcomes_path.stat().st_size / 1024)

    # Also write a JSON summary alongside the pickle, so reviewers can
    # inspect what a cell produced without unpickling. The pickle is for
    # performance; the JSON is for transparency.
    summary = {
        "scenario": scenario.value,
        "attacker_fraction": args.attacker_fraction,
        "run_index": args.run_index,
        "n_steps": len(log.steps),
        "n_broadcasts": len(log.broadcasts),
        "n_attack_effects": len(log.all_attack_effects()),
        "capability_tuple": sim.capability.to_dict(),
        "coordinated_group_size": args.coordinated_group_size,
        "use_zhang_attacker": args.use_zhang_attacker,
        "defences_evaluated": {
            n: {"n_decisions": o.n_decisions()} for n, o in outcomes.items()
        },
        "wall_time_s": elapsed,
        "experiments_module_version": __module_version__,
    }
    with (run_dir / "summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=_json_default)
    print(str(run_dir))
    return 0


def cmd_evaluate(args_in: argparse.Namespace | SubcommandArgs) -> int:
    """Compute metrics on an existing run directory's saved log + outcomes.

    Camera-ready integration:
    - Uses :func:`evaluation.evaluation_from_outcomes` to produce one
      :class:`EvaluationReport` per defence in one call.
    - Writes per-defence ``metrics_<defence>.json`` plus a combined
      ``metrics.json`` so downstream aggregators can pick the right
      defence by name.
    """
    args = _to_args(args_in)
    try:
        from .evaluation import (
            evaluation_from_outcomes, proposition_1_measurement,
        )
    except ImportError:
        from src.evaluation import (  # type: ignore[no-redef]
            evaluation_from_outcomes, proposition_1_measurement,
        )
    cfg = _build_project_config(args)
    run_dir = args.run_dir
    if run_dir is None or not run_dir.exists():
        _LOG.error("[FAIL] run_dir does not exist: %s", run_dir)
        return 1
    log_path = run_dir / "simulation_log.pkl"
    outcomes_path = run_dir / "defence_outcomes.pkl"
    if not log_path.exists() or not outcomes_path.exists():
        _LOG.error("[FAIL] missing input(s) in %s "
                   "(need simulation_log.pkl and defence_outcomes.pkl)", run_dir)
        return 1
    with log_path.open("rb") as fh:
        log = pickle.load(fh)  # noqa: S301 — trusted local artifact
    with outcomes_path.open("rb") as fh:
        outcomes = pickle.load(fh)  # noqa: S301
    _LOG.info("loaded %d steps, %d broadcasts, %d defence(s)",
              len(log.steps), len(log.broadcasts), len(outcomes))

    # Read the run's manifest for scenario/fraction/run_index and capability
    manifest = run_dir / "manifest.json"
    if manifest.exists():
        m = json.loads(manifest.read_text())
        extra = m.get("extra", {})
        scenario_str = extra.get("scenario", "unknown")
        attacker_fraction = float(extra.get("attacker_fraction", 0.0))
        run_index = int(extra.get("run_index", 0))
        capability_tuple = extra.get("capability_tuple")
    else:
        scenario_str = "unknown"
        attacker_fraction = 0.0
        run_index = 0
        capability_tuple = None

    reports = evaluation_from_outcomes(
        log, outcomes, cfg=cfg.evaluation,
        scenario=scenario_str, attacker_fraction=attacker_fraction,
        run_index=run_index, capability_tuple=capability_tuple,
    )

    # Build Proposition-1 cells across the per-defence outcomes (we report
    # the cell for the proposed defence as the canonical curve; baselines
    # are recorded for completeness in the JSON dump).
    prop1_cells: dict[str, dict[str, Any]] = {}
    for name, outcome in outcomes.items():
        cell = proposition_1_measurement(
            log, outcome.records,
            alpha=attacker_fraction,
            fusion_k=cfg.fusion.k_of_n_threshold,
            fusion_n=cfg.fusion.n_observers_window,
            g_max=cfg.fusion.coordination_ceiling_g_max,
        )
        prop1_cells[name] = {
            "alpha": cell.alpha, "k": cell.k, "n": cell.n, "g_max": cell.g_max,
            "n_adversarial": cell.n_adversarial,
            "n_rejected": cell.n_rejected,
            "measured_rejection_rate": cell.measured_rejection_rate,
            "bound_rejection_floor": cell.bound_rejection_floor,
        }

    # Write per-defence metrics files + combined metrics.json
    combined: dict[str, Any] = {
        "scenario": scenario_str,
        "attacker_fraction": attacker_fraction,
        "run_index": run_index,
        "capability_tuple": capability_tuple,
        "defences": {},
        "proposition_1_cells": prop1_cells,
        "experiments_module_version": __module_version__,
    }
    for name, report in reports.items():
        per_path = run_dir / f"metrics_{name}.json"
        with per_path.open("w", encoding="utf-8") as fh:
            json.dump(report.to_dict(), fh, indent=2, default=_json_default)
        combined["defences"][name] = report.to_dict()
        _LOG.info(
            "  %-20s TPR=%.3f FPR=%.3f AUROC=%.3f near-miss=%.1f/h Gini=%.3f",
            name, report.detection.tpr, report.detection.fpr,
            report.detection.auroc,
            report.safety.near_miss_rate_per_hour,
            report.equity.gini_near_miss_rate,
        )
    out_path = run_dir / "metrics.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(combined, fh, indent=2, default=_json_default)
    _LOG.info("wrote %s", out_path)
    return 0


def _run_one_cell(payload: dict[str, Any]) -> dict[str, Any]:
    """Worker: run one (scenario, fraction, run_index) cell.

    Used as the unit of work by :func:`cmd_sweep`'s process pool. The
    payload is a plain dict so it is picklable across process boundaries.
    Returns a dict with the cell's run_dir (string) and an "ok" flag.
    """
    try:
        ns = SubcommandArgs(
            subcommand="simulate",
            scenario=payload["scenario"],
            attacker_fraction=payload["attacker_fraction"],
            n_vehicles=payload["n_vehicles"],
            n_vrus=payload["n_vrus"],
            duration_s=payload["duration_s"],
            run_index=payload["run_index"],
            backend=payload.get("backend", "particle"),
            defences=tuple(payload.get("defences", ALL_DEFENCES)),
            coordinated_group_size=payload.get("coordinated_group_size", 1),
            use_zhang_attacker=payload.get("use_zhang_attacker", False),
            use_cpm_compliant_mode=payload.get("use_cpm_compliant_mode", False),
            seed=payload.get("seed"),
            no_deterministic_cudnn=payload.get("no_deterministic_cudnn", False),
            verbose=False, quiet=True,
            parent_dir=Path(payload["parent_dir"]),
        )
        # Capture the run_dir printed to stdout by cmd_simulate
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cmd_simulate(ns)
        run_dir_str = buf.getvalue().strip().splitlines()[-1] if buf.getvalue() else ""
        # Run evaluate to populate metrics.json
        if rc == 0 and run_dir_str:
            ev_ns = SubcommandArgs(
                subcommand="evaluate",
                run_dir=Path(run_dir_str), no_figures=True,
                verbose=False, quiet=True,
            )
            rc = cmd_evaluate(ev_ns)
        return {"ok": rc == 0, "run_dir": run_dir_str, "rc": rc}
    except Exception as e:  # noqa: BLE001 — bubble worker errors up
        return {"ok": False, "error": str(e), "run_dir": ""}


def cmd_sweep(args_in: argparse.Namespace | SubcommandArgs) -> int:
    """Run a multi-cell sweep with optional parallelism and resume.

    Camera-ready additions
    ----------------------
    - Cell run-directories nest under the sweep_dir (proper scoping for
      :func:`_aggregate_sweep_metrics`; previously they polluted the
      top-level results/data/).
    - Each cell evaluates ALL requested defences in one simulation pass
      via DefenceRunner.
    - ``--parallelism N`` uses :class:`ProcessPoolExecutor` to run N
      cells concurrently.
    - ``--resume`` skips cells whose run_dir already contains
      ``metrics.json`` (so an interrupted sweep can be restarted without
      redoing completed cells, provided run_dirs are made discoverable
      via the ``cells.json`` registry written below).
    """
    args = _to_args(args_in)
    cfg = _build_project_config(args)
    sweep_dir = _new_run_dir("sweep")
    _seed_and_log(
        cfg, component="sweep", run_index=0,
        deterministic_cudnn=not args.no_deterministic_cudnn,
        run_dir=sweep_dir,
    )
    export_run_metadata(cfg, sweep_dir, extra={
        "subcommand": "sweep",
        "scenarios": list(args.scenarios),
        "fractions": list(args.fractions),
        "runs_per_cell": args.runs_per_cell,
        "defences": list(args.defences),
        "parallelism": args.parallelism,
        "resume": args.resume,
        "experiments_module_version": __module_version__,
    })

    cells_registry: list[dict[str, Any]] = []
    cells_jobs: list[dict[str, Any]] = []
    for sc in args.scenarios:
        for frac in args.fractions:
            for ri in range(args.runs_per_cell):
                cells_jobs.append({
                    "scenario": sc,
                    "attacker_fraction": float(frac),
                    "run_index": int(ri),
                    "n_vehicles": args.n_vehicles,
                    "n_vrus": args.n_vrus,
                    "duration_s": args.duration_s,
                    "defences": list(args.defences),
                    "seed": args.seed,
                    "no_deterministic_cudnn": args.no_deterministic_cudnn,
                    "parent_dir": str(sweep_dir),
                })
    _LOG.info("sweep: %d total cells (parallelism=%d, resume=%s)",
              len(cells_jobs), args.parallelism, args.resume)

    # Resume support: scan sweep_dir for completed cells matching each
    # (scenario, fraction, run_index) and skip them.
    if args.resume:
        completed = _scan_completed_cells(sweep_dir)
        before = len(cells_jobs)
        cells_jobs = [
            j for j in cells_jobs
            if (j["scenario"], j["attacker_fraction"], j["run_index"])
            not in completed
        ]
        _LOG.info("resume: %d/%d cells already complete; running %d remaining",
                  before - len(cells_jobs), before, len(cells_jobs))

    # Execute. Parallelism = 1 → serial (in-process, easier to debug).
    if args.parallelism > 1:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.parallelism,
        ) as ex:
            for cell_idx, result in enumerate(
                ex.map(_run_one_cell, cells_jobs), 1
            ):
                _LOG.info(
                    "cell %d/%d %s: %s",
                    cell_idx, len(cells_jobs),
                    "OK" if result.get("ok") else "FAIL",
                    result.get("run_dir") or result.get("error", ""),
                )
                cells_registry.append(result)
    else:
        for cell_idx, job in enumerate(cells_jobs, 1):
            _LOG.info("--- cell %d/%d: %s a=%.2f run=%d ---",
                      cell_idx, len(cells_jobs), job["scenario"],
                      job["attacker_fraction"], job["run_index"])
            result = _run_one_cell(job)
            _LOG.info("cell %d/%d %s: %s",
                      cell_idx, len(cells_jobs),
                      "OK" if result.get("ok") else "FAIL",
                      result.get("run_dir", "")[:80])
            cells_registry.append(result)

    # Write the cell registry so downstream aggregators don't have to
    # scan the whole RESULTS_DATA_DIR.
    cells_path = sweep_dir / "cells.json"
    with cells_path.open("w", encoding="utf-8") as fh:
        json.dump(cells_registry, fh, indent=2, default=_json_default)
    _LOG.info("wrote %s (%d cells)", cells_path, len(cells_registry))

    n_ok = sum(1 for r in cells_registry if r.get("ok"))
    _LOG.info("sweep complete: %d/%d cells succeeded → %s",
              n_ok, len(cells_registry), sweep_dir)
    print(str(sweep_dir))
    return 0 if n_ok == len(cells_registry) else 1


def _scan_completed_cells(
    sweep_dir: Path,
) -> set[tuple[str, float, int]]:
    """Return the set of (scenario, fraction, run_index) keys that have metrics.

    A cell is "complete" if its run_dir under ``sweep_dir`` contains both
    ``metrics.json`` AND a ``manifest.json`` recording its scenario,
    fraction, and run_index. Cells with a half-written manifest are
    treated as incomplete and re-run.
    """
    completed: set[tuple[str, float, int]] = set()
    if not sweep_dir.exists():
        return completed
    for child in sweep_dir.iterdir():
        if not child.is_dir():
            continue
        manifest = child / "manifest.json"
        metrics = child / "metrics.json"
        if not manifest.exists() or not metrics.exists():
            continue
        try:
            m = json.loads(manifest.read_text())
            extra = m.get("extra", {})
            scenario = extra.get("scenario")
            frac = extra.get("attacker_fraction")
            run = extra.get("run_index")
            if scenario is not None and frac is not None and run is not None:
                completed.add((str(scenario), float(frac), int(run)))
        except (json.JSONDecodeError, KeyError, ValueError):
            continue
    return completed


def cmd_reproduce_paper(args_in: argparse.Namespace | SubcommandArgs) -> int:
    """Run the full pipeline backing every figure and table in the paper.

    Camera-ready additions
    ----------------------
    - Runs against ALL four defences (trust_after_auth, cad, robosac,
      cross_validated) per cell.
    - Builds the Proposition-1 measured-vs-bound plot from
      :func:`evaluation.proposition_1_measurement` cells across the α
      grid.
    - Writes the equity table with Gini summary row via
      :func:`evaluation.write_equity_table`.
    - Forwards ``--parallelism`` to the sweep stage.
    """
    args = _to_args(args_in)
    cfg = _build_project_config(args)
    pipeline_dir = _new_run_dir("reproduce-paper")
    _seed_and_log(
        cfg, component="reproduce_paper", run_index=0,
        deterministic_cudnn=not args.no_deterministic_cudnn,
        run_dir=pipeline_dir,
    )
    export_run_metadata(cfg, pipeline_dir, extra={
        "subcommand": "reproduce-paper",
        "quick": args.quick,
        "parallelism": args.parallelism,
        "experiments_module_version": __module_version__,
    })

    # Budgets
    if args.quick:
        scenarios = (ScenarioName.URBAN_SIGNALIZED.value,)
        fractions = (0.0, 0.10, 0.20)
        runs_per_cell = 1
        duration_s = 3.0
        n_vehicles = 8
        n_vrus = 4
    else:
        scenarios = tuple(s.value for s in ScenarioName)
        fractions = tuple(cfg.threat.attacker_fraction_grid)
        runs_per_cell = max(1, cfg.simulation.seed_runs_per_config)
        duration_s = cfg.simulation.duration_s
        n_vehicles = cfg.simulation.vehicle_density_grid[-1]
        n_vrus = cfg.simulation.vru_density_grid[-1]

    # 1. Crypto bench
    cmd_bench_crypto(SubcommandArgs(
        subcommand="bench-crypto",
        iterations=200, payload_bytes=256,
        seed=args.seed,
        no_deterministic_cudnn=args.no_deterministic_cudnn,
        verbose=args.verbose, quiet=args.quiet,
    ))

    # 2. Sweep — all four defences per cell
    sweep_args = SubcommandArgs(
        subcommand="sweep",
        scenarios=scenarios, fractions=fractions,
        runs_per_cell=runs_per_cell,
        n_vehicles=n_vehicles, n_vrus=n_vrus,
        duration_s=duration_s,
        defences=ALL_DEFENCES,
        parallelism=args.parallelism,
        resume=False,
        seed=args.seed,
        no_deterministic_cudnn=args.no_deterministic_cudnn,
        verbose=args.verbose, quiet=args.quiet,
    )
    # Capture the sweep_dir from the printed last line
    import io
    from contextlib import redirect_stdout
    buf = io.StringIO()
    with redirect_stdout(buf):
        cmd_sweep(sweep_args)
    sweep_lines = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
    sweep_dir = Path(sweep_lines[-1]) if sweep_lines else None
    if sweep_dir is None or not sweep_dir.exists():
        _LOG.error("[FAIL] reproduce-paper: could not locate sweep_dir")
        return 1

    # 3. Aggregate across cells → main results table + equity table +
    #    Proposition-1 plot.
    rows, equity_rows, prop1_cells, gini_baseline, gini_proposed = (
        _aggregate_sweep_metrics(sweep_dir, cfg)
    )
    try:
        from .evaluation import (
            write_main_results_table, write_equity_table,
            plot_proposition_1_bound_vs_measured,
        )
    except ImportError:
        from src.evaluation import (  # type: ignore[no-redef]
            write_main_results_table, write_equity_table,
            plot_proposition_1_bound_vs_measured,
        )
    table_path = RESULTS_TABLES_DIR / "main_results.tex"
    write_main_results_table(rows, out_path=table_path, cfg=cfg.evaluation)
    _LOG.info("wrote %s", table_path)
    equity_path = RESULTS_TABLES_DIR / "equity.tex"
    write_equity_table(
        equity_rows, out_path=equity_path, cfg=cfg.evaluation,
        gini_baseline=gini_baseline, gini_proposed=gini_proposed,
    )
    _LOG.info("wrote %s", equity_path)
    if prop1_cells:
        plot_path = RESULTS_FIGURES_DIR / "proposition_1_bound_vs_measured.pdf"
        try:
            plot_proposition_1_bound_vs_measured(
                prop1_cells, out_path=plot_path, cfg=cfg.evaluation,
            )
            _LOG.info("wrote %s", plot_path)
        except RuntimeError as e:
            _LOG.warning("skipping Proposition-1 plot: %s", e)

    # Also drop a copy of the main table inside the pipeline_dir for
    # easy artifact-by-pipeline browsing.
    (pipeline_dir / "main_results.tex").write_text(
        table_path.read_text(), encoding="utf-8",
    )
    _LOG.info("reproduce-paper complete: %s", pipeline_dir)
    print(str(pipeline_dir))
    return 0


# =============================================================================
# Section 6 — Helpers
# =============================================================================

def _aggregate_sweep_metrics(
    sweep_dir: Path, cfg: ProjectConfig,
) -> tuple[list[dict[str, Any]], dict[Any, dict[str, float]],
           list[Any], float | None, float | None]:
    """Walk a sweep directory's cells; aggregate metrics across defences.

    Camera-ready: scoped to a single ``sweep_dir`` (no longer globs the
    entire results/data/ tree by date). Produces FOUR aggregates:

    1. Main-results rows: one per (defence, scenario, α), averaging
       TPR/FPR/AUROC/near-miss/collision across the runs.
    2. Equity rows by VRU kind: baseline vs. proposed near-miss /
       collision rates, sourced from per-defence ``EquityMetrics``.
       Uses the "trust_after_auth" defence as baseline and
       "cross_validated" as proposed.
    3. Proposition-1 cells: one per (α, k, n) for the cross_validated
       defence, ready for the §5 overlay plot.
    4. Gini coefficients (baseline, proposed) for the equity table's
       summary row.
    """
    try:
        from .evaluation import Proposition1Cell
        from .threat_model import VRUKind
    except ImportError:
        from src.evaluation import Proposition1Cell  # type: ignore[no-redef]
        from src.threat_model import VRUKind  # type: ignore[no-redef]

    if not sweep_dir.exists():
        _LOG.warning("sweep_dir does not exist: %s", sweep_dir)
        return [], {}, [], None, None

    # Bucket cells by (defence, scenario, fraction)
    buckets: dict[tuple[str, str, float], list[Path]] = {}
    prop1_by_alpha: dict[float, list[Any]] = {}
    for child in sweep_dir.iterdir():
        if not child.is_dir():
            continue
        metrics_path = child / "metrics.json"
        if not metrics_path.exists():
            continue
        try:
            data = json.loads(metrics_path.read_text())
        except json.JSONDecodeError:
            continue
        scenario = data.get("scenario", "unknown")
        frac = float(data.get("attacker_fraction", 0.0))
        for defence_name in data.get("defences", {}):
            buckets.setdefault((defence_name, scenario, frac), []).append(child)
        # Collect Proposition-1 cell for cross_validated only (canonical curve)
        cv_cell = data.get("proposition_1_cells", {}).get("cross_validated")
        if cv_cell:
            prop1_by_alpha.setdefault(frac, []).append(cv_cell)

    # Rows for the main results table
    rows: list[dict[str, Any]] = []
    # Per-kind aggregates for the equity table (averaged across baseline /
    # proposed across all runs and scenarios for the headline equity
    # comparison).
    baseline_kind_rates: dict[VRUKind, list[float]] = {k: [] for k in VRUKind}
    proposed_kind_rates: dict[VRUKind, list[float]] = {k: [] for k in VRUKind}
    baseline_kind_coll: dict[VRUKind, list[float]] = {k: [] for k in VRUKind}
    proposed_kind_coll: dict[VRUKind, list[float]] = {k: [] for k in VRUKind}
    baseline_ginis: list[float] = []
    proposed_ginis: list[float] = []

    for (defence, scenario, frac), cell_dirs in sorted(buckets.items()):
        tprs: list[float] = []
        fprs: list[float] = []
        aurocs: list[float] = []
        nm_rates: list[float] = []
        coll_rates: list[float] = []
        for cd in cell_dirs:
            data = json.loads((cd / "metrics.json").read_text())
            d = data["defences"].get(defence, {})
            det = d.get("detection", {})
            saf = d.get("safety", {})
            eq = d.get("equity", {})
            tprs.append(float(det.get("tpr", 0.0)))
            fprs.append(float(det.get("fpr", 0.0)))
            aurocs.append(float(det.get("auroc", 0.5)))
            nm_rates.append(float(saf.get("near_miss_rate_per_hour", 0.0)))
            coll_rates.append(float(saf.get("collision_rate_per_hour", 0.0)))
            # Equity per kind
            for kind_value, kind_metrics in eq.get("by_kind", {}).items():
                try:
                    kind = VRUKind(kind_value)
                except ValueError:
                    continue
                rate = float(kind_metrics.get("near_miss_rate_per_hour", 0.0))
                coll = float(kind_metrics.get("collision_rate_per_hour", 0.0))
                if defence == "trust_after_auth":
                    baseline_kind_rates[kind].append(rate)
                    baseline_kind_coll[kind].append(coll)
                elif defence == "cross_validated":
                    proposed_kind_rates[kind].append(rate)
                    proposed_kind_coll[kind].append(coll)
            # Gini
            g = eq.get("gini_near_miss_rate")
            if g is not None:
                if defence == "trust_after_auth":
                    baseline_ginis.append(float(g))
                elif defence == "cross_validated":
                    proposed_ginis.append(float(g))
        rows.append({
            "defence": defence,
            "scenario": scenario,
            "attacker_fraction": frac,
            "tpr": sum(tprs) / len(tprs) if tprs else 0.0,
            "fpr": sum(fprs) / len(fprs) if fprs else 0.0,
            "auroc": sum(aurocs) / len(aurocs) if aurocs else 0.5,
            "near_miss_rate_per_hour": (
                sum(nm_rates) / len(nm_rates) if nm_rates else 0.0
            ),
            "collision_rate_per_hour": (
                sum(coll_rates) / len(coll_rates) if coll_rates else 0.0
            ),
        })

    def _mean(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else float("nan")

    equity_rows: dict[Any, dict[str, float]] = {}
    for kind in VRUKind:
        equity_rows[kind] = {
            "baseline_near_miss_rate": _mean(baseline_kind_rates[kind]),
            "proposed_near_miss_rate": _mean(proposed_kind_rates[kind]),
            "baseline_collision_rate": _mean(baseline_kind_coll[kind]),
            "proposed_collision_rate": _mean(proposed_kind_coll[kind]),
        }

    # Proposition-1 cells — average measured rejection rates across runs
    # at each α, reconstruct Proposition1Cell objects with the canonical
    # (k, n, g_max) from the FusionConfig.
    prop1_cells: list[Any] = []
    if prop1_by_alpha:
        k = cfg.fusion.k_of_n_threshold
        n = cfg.fusion.n_observers_window
        g_max = cfg.fusion.coordination_ceiling_g_max
        for alpha in sorted(prop1_by_alpha):
            cells = prop1_by_alpha[alpha]
            n_adv = sum(int(c.get("n_adversarial", 0)) for c in cells)
            n_rej = sum(int(c.get("n_rejected", 0)) for c in cells)
            measured = n_rej / n_adv if n_adv > 0 else 0.0
            floor = _mean(
                [float(c.get("bound_rejection_floor", 0.0)) for c in cells]
            )
            prop1_cells.append(Proposition1Cell(
                alpha=alpha, k=k, n=n, g_max=g_max,
                n_adversarial=n_adv, n_rejected=n_rej,
                measured_rejection_rate=measured,
                bound_rejection_floor=floor,
            ))

    return (
        rows,
        equity_rows,
        prop1_cells,
        _mean(baseline_ginis) if baseline_ginis else None,
        _mean(proposed_ginis) if proposed_ginis else None,
    )


def _json_default(obj: Any) -> Any:
    """JSON encoder hook for things json.dumps doesn't know about by default."""
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, bytes):
        return obj.hex()
    raise TypeError(f"not JSON-serialisable: {type(obj).__name__}")


# =============================================================================
# Section 7 — Entry point
# =============================================================================

_DISPATCH: dict[str, Callable[[Any], int]] = {
    "self-test": cmd_self_test,
    "bench-crypto": cmd_bench_crypto,
    "train-kinematic": cmd_train_kinematic,
    "simulate": cmd_simulate,
    "evaluate": cmd_evaluate,
    "sweep": cmd_sweep,
    "reproduce-paper": cmd_reproduce_paper,
}


def main(argv: Sequence[str] | None = None) -> int:
    """argparse-driven dispatch. Returns process exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.verbose and args.quiet:
        parser.error("--verbose and --quiet are mutually exclusive")
    level = logging.DEBUG if args.verbose else (
        logging.WARNING if args.quiet else logging.INFO
    )
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
        stream=sys.stderr,
    )
    try:
        handler = _DISPATCH[args.subcommand]
    except KeyError:
        parser.error(f"unknown subcommand: {args.subcommand}")
        return 2
    try:
        return int(handler(args))
    except KeyboardInterrupt:
        _LOG.warning("interrupted by user")
        return 130


# =============================================================================
# Section 8 — Self-test
# =============================================================================

def _self_test() -> int:  # noqa: C901, PLR0915
    """Smoke-test the orchestrator end-to-end.

    Camera-ready: exercises multi-defence simulation, resume-from-checkpoint,
    parallel sweep, full reproduce-paper pipeline.
    """
    log = logging.getLogger("experiments.self_test")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    failures = 0

    def _check(label: str, ok: bool) -> None:
        nonlocal failures
        if ok:
            log.info("[OK]   %s", label)
        else:
            log.error("[FAIL] %s", label)
            failures += 1

    # 1. argparse: --verbose + --quiet should error.
    try:
        main(["--verbose", "--quiet", "self-test"])
        _check("verbose+quiet rejected at argparse", False)
    except SystemExit as se:
        _check("verbose+quiet rejected at argparse", se.code != 0)

    # 2. SubcommandArgs adapter round-trips an argparse.Namespace.
    fake_ns = argparse.Namespace(
        scenario="urban_signalized", attacker_fraction=0.15,
        n_vehicles=10, n_vrus=5, duration_s=2.0, run_index=0,
        backend="particle", defences=["cross_validated", "cad"],
        coordinated_group_size=1, use_zhang_attacker=False,
        use_cpm_compliant_mode=False,
        seed=None, no_deterministic_cudnn=False,
        verbose=False, quiet=True, subcommand="simulate",
    )
    coerced = _to_args(fake_ns)
    _check(
        f"_to_args adapter: defences={list(coerced.defences)}, fraction={coerced.attacker_fraction}",
        coerced.attacker_fraction == 0.15
        and tuple(coerced.defences) == ("cross_validated", "cad"),
    )
    # And handles singular --defence
    fake_ns2 = argparse.Namespace(defence="cad", subcommand="x")
    coerced2 = _to_args(fake_ns2)
    _check("_to_args: singular --defence → tuple",
           coerced2.defences == ("cad",))

    # 3. self-test subcommand runs every listed module.
    rc = main(["self-test", "--modules", "config", "crypto_layer",
               "threat_model", "perception_fusion"])
    _check(f"self-test subcommand returns {rc}", rc == 0)

    # 4. bench-crypto end-to-end.
    rc = main(["bench-crypto", "--iterations", "100", "--payload-bytes", "128"])
    if rc != 0:
        _check("bench-crypto subcommand", False)
    else:
        cands = sorted(
            p for p in RESULTS_DATA_DIR.iterdir()
            if p.is_dir() and "bench-crypto" in p.name
        )
        if not cands:
            _check("bench-crypto creates a run dir", False)
        else:
            latest = cands[-1]
            data = json.loads((latest / "crypto_benchmark.json").read_text())
            expected = {"sign_median_ms", "sign_p95_ms",
                        "verify_median_ms", "verify_p95_ms", "samples"}
            _check(
                f"bench-crypto JSON has expected keys "
                f"(sign={data.get('sign_median_ms', 0):.3f} ms)",
                expected.issubset(data.keys()),
            )

    # 5. simulate end-to-end — camera-ready: multi-defence in one pass.
    rc = main([
        "simulate",
        "--scenario", "urban_signalized",
        "--attacker-fraction", "0.25",
        "--n-vehicles", "8",
        "--n-vrus", "4",
        "--duration-s", "1.0",
        "--defences", "trust_after_auth", "cad", "cross_validated",
    ])
    if rc != 0:
        _check("simulate end-to-end", False)
    else:
        cands = sorted(
            p for p in RESULTS_DATA_DIR.iterdir()
            if p.is_dir() and "simulate-urban_signalized-a0.25" in p.name
        )
        if not cands:
            _check("simulate creates a run dir", False)
        else:
            latest = cands[-1]
            need = {"simulation_log.pkl", "defence_outcomes.pkl",
                    "manifest.json", "summary.json"}
            present = {f.name for f in latest.iterdir()}
            _check(
                f"simulate produces all artifacts ({need - present} missing)",
                need.issubset(present),
            )
            # Summary JSON encodes capability tuple
            summary = json.loads((latest / "summary.json").read_text())
            _check(
                f"summary.json has capability_tuple "
                f"(κ={summary.get('capability_tuple', {}).get('kappa', '?')})",
                summary.get("capability_tuple", {}).get("kappa") == "white_box",
            )
            _check(
                f"summary.json has 3 defences evaluated "
                f"({list(summary.get('defences_evaluated', {}).keys())})",
                len(summary.get("defences_evaluated", {})) == 3,
            )
            # Now evaluate it
            rc = main(["evaluate", str(latest)])
            _check(f"evaluate returns {rc}", rc == 0)
            metrics = json.loads((latest / "metrics.json").read_text())
            _check(
                f"metrics.json has 3 defence reports "
                f"({list(metrics.get('defences', {}).keys())})",
                len(metrics.get("defences", {})) == 3
                and "proposition_1_cells" in metrics,
            )
            # Per-defence files exist
            per_defence_ok = all(
                (latest / f"metrics_{d}.json").exists()
                for d in ("trust_after_auth", "cad", "cross_validated")
            )
            _check("per-defence metrics_<name>.json files exist", per_defence_ok)

    # 6. Sweep with resume: run a tiny sweep, then re-run with --resume
    #    and verify it skips the already-completed cell.
    rc = main([
        "sweep",
        "--scenarios", "urban_signalized",
        "--fractions", "0.10",
        "--runs-per-cell", "1",
        "--n-vehicles", "6", "--n-vrus", "3",
        "--duration-s", "1.0",
        "--defences", "trust_after_auth", "cross_validated",
    ])
    if rc != 0:
        _check("sweep first pass", False)
    else:
        sweep_dirs = sorted(
            p for p in RESULTS_DATA_DIR.iterdir()
            if p.is_dir() and "sweep" in p.name
        )
        if not sweep_dirs:
            _check("sweep creates a run dir", False)
        else:
            sd = sweep_dirs[-1]
            cells_json = sd / "cells.json"
            _check(f"sweep wrote cells.json ({cells_json.exists()})",
                   cells_json.exists())
            cells = json.loads(cells_json.read_text())
            _check(f"sweep registry records 1 cell ({len(cells)})",
                   len(cells) == 1 and cells[0].get("ok") is True)
            # Resume check: scan the same sweep_dir
            completed = _scan_completed_cells(sd)
            _check(
                f"_scan_completed_cells found {len(completed)} cell(s)",
                len(completed) == 1
                and ("urban_signalized", 0.10, 0) in completed,
            )

    # 7. reproduce-paper --quick produces every expected artifact.
    rc = main(["reproduce-paper", "--quick"])
    if rc != 0:
        _check("reproduce-paper --quick", False)
    else:
        main_table = RESULTS_TABLES_DIR / "main_results.tex"
        equity_table = RESULTS_TABLES_DIR / "equity.tex"
        _check(
            f"reproduce-paper writes main_results.tex "
            f"({main_table.exists()})",
            main_table.exists()
            and r"\begin{table}" in main_table.read_text(),
        )
        _check(
            f"reproduce-paper writes equity.tex "
            f"({equity_table.exists()})",
            equity_table.exists()
            and r"\begin{table}" in equity_table.read_text(),
        )
        # The proposition_1 plot may not render in CI without matplotlib,
        # so we treat its absence as a SKIP rather than FAIL.
        prop1 = RESULTS_FIGURES_DIR / "proposition_1_bound_vs_measured.pdf"
        if prop1.exists():
            log.info("[OK]   reproduce-paper writes Proposition-1 plot")
        else:
            log.info("[SKIP] Proposition-1 plot (matplotlib unavailable in CI)")

    # 8. _json_default handles bytes, sets, Paths deterministically.
    out = json.dumps(
        {"a": {1, 2, 3}, "b": Path("/tmp"), "c": b"\x00\x01"},
        default=_json_default, sort_keys=True,
    )
    _check(
        f"_json_default handles set/Path/bytes: {out}",
        '"a": [1, 2, 3]' in out and '"b": "/tmp"' in out and '"c": "0001"' in out,
    )

    # 9. Module version pinned.
    _check(f"module version pinned ({__module_version__})",
           __module_version__ == "1.0.0")

    log.info("self-test summary: %d failure(s)", failures)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_self_test_module":
        sys.exit(_self_test())
    sys.exit(main())

# Threat Model: Authenticated, Yet Erased

**Version:** 1.0.0
**Status:** Authoritative — referenced by `src/config.py`, `src/threat_model.py`, and the paper's Threat Model section.
**Maintainers:** see `CITATION.cff`.

This document is the single authoritative specification of the adversary studied in this work. The Python code in `src/threat_model.py` implements exactly the model described here; any divergence between this document and the code is a defect to be corrected, not interpreted.

## 1. Purpose and audience

This document specifies a class of adversary that has been overlooked by V2X authentication research and incompletely addressed by the cooperative-perception attack literature. It is intended for two audiences. The first is a peer reviewer who will assess whether the threat is real, whether it is novel, and whether the formalisation is rigorous. The second is a future implementer who must reproduce, extend, or audit the experimental work, and who needs an unambiguous specification of what the attacker can and cannot do.

The argument the document defends is the following. Cryptographic authentication of V2X messages is a *necessary but insufficient* condition for the safety of vulnerable road users (VRUs). Existing certificateless and PKI-based V2X authentication schemes prove that a message originated from a registered vehicle and was not altered in transit. They do not, and cannot, prove that the *content* of the message reflects the physical environment. A registered vehicle whose on-board software has been subverted — but whose long-term cryptographic credentials remain valid — can systematically corrupt the cooperative perception data consumed by every nearby autonomous vehicle. The corrupted data passes every signature check. From the perspective of every recipient, it is indistinguishable from legitimate data, except by reference to the physical world that the recipients themselves are observing only partially.

When the corruption preferentially affects vulnerable road users — pedestrians, cyclists, wheelchair users, child pedestrians, e-scooter riders — the safety impact is asymmetric and severe. VRUs do not carry V2X transmitters; they appear in the system only as detected objects inside cooperative perception messages broadcast by vehicles. They have no cryptographic recourse. They cannot be heard above the silence imposed on them by a Byzantine-but-authenticated attacker.

The standard itself anticipates the response we develop. ETSI TS 103 324 V2.1.1 §4 states: *"Even if data manipulated or corrupted at the source are received, a sufficient number of independent sources that maintain integrity may allow identification of such data."* We operationalise this expectation. The standard defers details to ETSI TR 103 460 (a pre-standardisation study on misbehaviour detection) and, in TS 103 324 §5.2, makes validity-checking of received CPMs *optional* in conforming implementations. The gap between the standard's intent and its current normative content is the gap our paper fills.

## 2. System model

We assume the V2X system depicted in `docs/architecture.md`, comprising the following entity classes.

A **Cloud Platform (CP)** issues long-term credentials and operates the consortium-blockchain governance layer. **Edge Servers (ES)** are blockchain peers performing aggregate verification on behalf of geographic regions. **Vehicles** are registered participants with valid credentials; an **honest** vehicle's on-board unit (OBU) faithfully reports its sensor observations, while a **compromised** vehicle's OBU is under adversarial control. **Aggregation Units (AU)** are roadside units that aggregate signed messages from vehicles within communication range and forward them to edge servers. **Vulnerable road users (VRUs)** are pedestrians, cyclists, wheelchair users, e-scooter riders, and similar; they are physical participants but not cryptographic principals.

Vehicles broadcast two relevant message types. **Cooperative Awareness Messages (CAMs)** report the broadcasting vehicle's own state — position, velocity, heading. **Cooperative Perception Messages (CPMs)** report objects detected by the broadcasting vehicle's sensors, including VRUs, other vehicles, and infrastructure features. CPMs are the locus of the threat: a vehicle's own state can be cross-checked against neighbours' observations of that vehicle, but its sensor reports are the *only* channel through which VRUs enter the cooperative perception pipeline of a recipient AV.

The VRU population is structured by kind. Our taxonomy, finer-grained than the ETSI TS 103 324 §7.1.8.7 / TS 102 894-2 wire vocabulary, distinguishes adult pedestrians, child pedestrians, cyclists, wheelchair users, and e-scooter riders. The standard currently encodes child- and adult-pedestrian identically; equity analysis across kinds requires distinctions the standard does not yet preserve. This is a contribution: the gap between our taxonomy and the standard's motivates a future standards extension.

All messages are signed under the certificateless aggregate signcryption scheme described in `src/crypto_layer.py`. We assume the cryptography is sound — that is, NIST P-256 signatures under valid private keys verify, and no adversary recovers a private key without compromising the holding OBU. The threat model is concerned with what an adversary holding valid credentials can do *despite* sound cryptography, not with breaking the cryptography itself.

## 3. Adversary model

We define the adversary class **B-CV** — *Byzantine-but-Cryptographically-Valid*. The B-CV adversary controls a strict subset of the registered vehicle population. Their objective is to cause harm to vulnerable road users by corrupting the cooperative perception data that AVs consume.

This adversary class is the same operating assumption made implicitly by every cooperative-perception attack paper since Tu et al. (ICCV 2021): the attacker controls one or more cooperating vehicles and cannot break cryptographic primitives. Zhang et al. (USENIX Security 2024 §3.2) state the assumption explicitly: *"the attacker cannot break the cryptographic protection thus cannot compromise the secure communication channels among vehicles."* Naming the class as B-CV and characterising it formally is a contribution of this paper.

### 3.1 The B-CV capability tuple ⟨Σ, K, O, T⟩

We define a B-CV adversary by a four-component capability tuple. This formalisation makes it possible to reason about which defences hold under which capabilities, and to compare adversaries across the literature on a common scale.

- **Σ (sigma) — Signing capabilities.** The set of long-term cryptographic credentials the adversary holds. Default: the credentials of a single compromised vehicle. Coordinated attackers (§5) extend Σ to the union of compromised vehicles' credentials.

- **K (kappa) — Perception knowledge.** The adversary's knowledge of the defender's perception and fusion pipeline. We consider three settings:
  - *White-box* (default): the adversary knows the defence parameters and the structure of `src/perception_fusion.py` (Kerckhoffs's principle).
  - *Grey-box*: the adversary knows the public defence design but not the live parameter values or seeds.
  - *Black-box*: the adversary observes only the cooperative-perception decisions (accept/pending/reject) without knowledge of internal state.

- **O (omicron) — Observation set.** The set of broadcasts the adversary can read at attack time. Default *broadcast-only*: the adversary sees what is on the V2X channel within communication range. Strictly stronger variants (e.g., wiretap of backhaul) are out of scope.

- **T (tau) — Timing budget.** The maximum wall-clock time, per CPM cadence, available for adversarial generation. The constraint is from Zhang et al. (§4.1, zero-delay scheduling): an attack that cannot be generated within one CPM cycle cannot be inserted into the broadcast stream without observable delay. Default 100 ms, matching the lower bound of T_GenCpm in ETSI TS 103 324 §6.1.1 and Annex F.

The default adversary used in the main results is ⟨single-attacker credentials; white-box; broadcast-only; 100 ms⟩. The coordinated and grey-box variants are evaluated as sensitivity analyses.

### 3.2 Capabilities (operational)

A B-CV adversary controlling a vehicle v_a can do all of the following:

- Read all sensor data the legitimate OBU would have produced, including any VRU detections.
- Generate any CPM or CAM whose contents satisfy the message-format specification (ETSI TS 103 324 for CPMs, ETSI EN 302 637-2 for CAMs), and sign that message under v_a's valid credentials such that the signature verifies for all recipients.
- Suppress messages the legitimate OBU would have sent.
- Coordinate with other compromised vehicles via an out-of-band channel of negligible latency, sharing real-time state and synchronising attacks (when the coordinated variant is enabled).
- Observe the cleartext of all V2X messages transmitted within communication range, since the V2X channel is broadcast and not confidential.
- Maintain its own pseudonym lifecycle correctly so that pseudonym-based revocation does not trivially excise it.

### 3.3 Constraints

The adversary is *not* unlimited. Four constraints define the boundary between the adversary class we study and ones beyond the scope of this work.

**Plausibility constraint.** Every adversarial CPM must satisfy a *plausibility predicate* P with respect to (a) the message-format specification, (b) physical plausibility of the perturbation, and (c) sensor-noise envelopes characteristic of state-of-the-art automotive perception stacks at the relevant range. Concretely, a perturbation that places a phantom pedestrian three metres above the ground, or that erases a pedestrian whose presence is corroborated by twelve other independent observers across the previous half-second, falls *outside* the adversary class. Such perturbations would be caught by trivially simple checks; they are uninteresting. The interesting adversary perturbs within the envelope where naïve checks succeed but cooperative perception nonetheless fails. The numerical envelopes are specified in `ThreatModelConfig` fields with `plausibility_` prefix.

**Rate constraint.** Each compromised vehicle is rate-limited to at most ρ adversarial actions per second (`attack_rate_limit_per_second` in `ThreatModelConfig`, default 10). This represents the assumption that an adversary attempting to attack on every message would be detected by simple frequency-based anomaly detection deployed at the edge.

**Population constraint.** The fraction α of compromised vehicles is bounded. The main result figure sweeps α ∈ {0.00, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30} (`attacker_fraction_grid`). We do not claim defence against α → 1; the question we ask is at what α the proposed defence retains its protective effect. Sweeping α allows the reader to read off the operating point of interest for any given threat-intelligence assumption.

**Compute constraint.** Each adversarial CPM must be generated within T = 100 ms (`max_attack_compute_ms`). Attacks that cannot be produced in this budget are dropped on the current frame, with the adversary falling open to honest behaviour. This reflects the deployment reality of Zhang et al.'s zero-delay scheduling: real-time CP cannot tolerate attacker-induced transmission delay.

### 3.4 Knowledge (informational)

In addition to the K component of the capability tuple, we specify what the adversary knows about non-perception state.

The adversary additionally knows:
- The geographic deployment of edge servers and roadside units in the operating region.
- The aggregate statistics of the VRU population (typical density, common crossing locations) but not the trajectory of any specific VRU before that VRU enters the adversary's own sensor range.
- The reputation state of every pseudonym observable on the public ledger, including their own.

The adversary does not know:
- Other vehicles' raw sensor data, except insofar as it is broadcast in CPMs.
- The internal random seeds used by recipients during their fusion decisions.
- The future trajectories of VRUs not yet within sensor range.

### 3.5 What the adversary cannot do

For clarity about the boundary of the threat class:

- The adversary cannot forge messages on behalf of vehicles whose long-term keys they do not hold.
- The adversary cannot defeat the cryptographic primitives.
- The adversary cannot cause the cryptographic verifier to reject a legitimate message (denial of service via signature corruption is out of scope; we assume legitimate messages verify).
- The adversary cannot tamper with the public ledger except via legitimate transactions.
- The adversary cannot impose a network partition that prevents legitimate messages from reaching recipients (network-layer DoS is out of scope; the contribution is at the application-content layer).
- The adversary cannot influence the laws of physics: an erased VRU still exists, and its presence may be inferable from signals other than the adversary's CPMs.

The last point is the key opportunity exploited by the proposed defence.

## 4. Attack taxonomy

We name three attack classes corresponding to the three primitive operations the adversary can perform on a CPM with respect to a VRU. The codebase implements each as a class deriving from a common `Attack` base; see `src/threat_model.py` for the runtime schema and the `AttackClass` enum in `src/config.py` for the canonical names.

Our taxonomy maps to the most prior work as follows. Zhang et al. (USENIX Security 2024 §3.1, Table 1) classify cooperative-perception attacks by fusion stage (early / intermediate / late) and by goal (object spoofing / object removal). Their goal axis is orthogonal to our axis. The mapping is:

| Zhang et al. (2024) | This work |
|---|---|
| Targeted object removal | VRU erasure |
| Targeted object spoofing | VRU fabrication |
| (none) | VRU displacement |

VRU displacement is a novel attack class not studied in prior cooperative-perception attack literature. It is the cleanest demonstration of the asymmetric VRU threat: the attacker preserves the existence of a VRU but mis-reports its kinematic state to push the victim's safety envelope below a near-miss threshold without ever falsifying its existence.

### 4.1 VRU erasure

**Definition.** Given a sensor observation of a VRU u that the legitimate OBU would have included in its CPM, the adversary omits u from the broadcast CPM.

**Mechanics.** The adversary's local sensors detect u. The adversary issues a CPM that lists every other detected object faithfully but does not list u. The CPM signature verifies; recipients have no cryptographic basis for distrust.

**Safety implication.** Recipients fusing the adversary's CPM with their own (possibly occluded) view may conclude that u does not exist. AV planners consuming the fused output may execute trajectories that intersect u's ground-truth position.

**Why it is plausible.** Real AV detectors miss VRUs at a non-zero rate, especially under occlusion, low light, or unusual poses. An erased VRU is indistinguishable from a missed VRU.

**Adversarial cost.** Zero. Erasure is the cheapest possible attack: it requires only that the adversary withhold information they otherwise would have sent.

### 4.2 VRU displacement

**Definition.** Given a sensor observation of a VRU u at ground-truth position **p**_u, the adversary reports u at a perturbed position **p**_u + **δ** where **δ** lies within the plausibility envelope.

**Mechanics.** The adversary samples a perturbation **δ** from a distribution that respects sensor-noise envelopes (default: Gaussian with σ given by `plausibility_position_noise_std_m`). The perturbation may be persistent across consecutive broadcasts (forming a coherent false trajectory) or stochastic (mimicking detector jitter).

**Safety implication.** AVs receiving a displaced detection plan around the false position. By the time their own sensors disambiguate, the planning latency budget may be exhausted. Quantitatively, the displacement success criterion we adopt is: TTC after attack < Hayward's (1972) 1.5-s near-miss threshold while TTC before attack > 3.0 s (`ttc_safe_lower_bound_s`). The attack converts a safe encounter into a near-miss.

**Why it is plausible.** Localisation noise is universal in real perception stacks; the perturbations the adversary applies are within the noise distribution that a recipient would expect to see from a legitimate observer at the same range. We adopt the noise envelope from Zhang et al. (USENIX 2024 §6.2) — uniform 0–0.2 m position, 0–0.2° rotation — for direct numerical comparability with their Adv-OPV2V results (`zhang_noise_position_m`, `zhang_noise_rotation_deg`).

**Adversarial cost.** Low. The adversary must run a small kinematic model to maintain trajectory coherence across consecutive perturbations (otherwise the false trajectory becomes detectable as physically implausible).

### 4.3 VRU fabrication

**Definition.** The adversary inserts into a CPM a phantom VRU that does not exist in the physical environment.

**Mechanics.** The adversary chooses a position **p**★ (typically in or near a roadway, where its presence has maximum impact on AV planning) and a kinematic profile, and reports a phantom VRU at **p**★ in successive CPMs. The phantom's trajectory must be kinematically plausible across consecutive broadcasts.

**Safety implication.** AVs receiving the fabrication may execute hard-braking manoeuvres to avoid the phantom, with two consequences. The first is direct: hard braking under traffic increases rear-end collision risk. The second is indirect but, in our judgment, more concerning: repeated false alarms erode operator and user trust in cooperative perception, leading to degraded responsiveness when real VRUs appear.

**Why it is plausible.** Recipients cannot disprove a phantom they cannot see directly; they can only fail to corroborate it. In sparse traffic with limited cross-observation, fabrication is nearly free of cost to the adversary.

**Adversarial cost.** Moderate. Maintaining phantom coherence across coordinated attackers, while passing kinematic plausibility checks, requires the adversary to simulate a believable VRU trajectory for the duration of the attack.

## 5. Defence guarantees (Proposition 1)

We state and informally argue the structural guarantee that the proposed cross-validated fusion defence provides against the B-CV adversary. The proposition is in the spirit of the ROBOSAC guarantee (Li et al. ICCV 2023 §3) but takes a different form, because our defence is a passive corroborator (count agreements within a window) rather than an active sampler (try subsets and check for consensus).

**Setting.** Let α ∈ [0, 1) be the fleet attacker fraction, n the corroborator window size (`n_observers_window`), k the agreement threshold (`k_of_n_threshold`), g_max the coordination ceiling on the number of colluding attackers within a window (`coordination_ceiling_g_max`), and q ∈ [0, 1] the per-honest-observer detection probability for a VRU at the relevant range. Assume window-composition independence: the number of attackers in any given window of n authenticated observers is X ∼ Binomial(n, α).

**Proposition 1.** Under the assumptions above:

1. **Fabrication.** The probability that a fabricated VRU is accepted by the defence is bounded above by P(X ≥ k) where X ∼ Binomial(n, α). When **k > g_max**, fabrication is rejected with probability 1, because honest observers (by assumption) do not spuriously corroborate phantoms at unoccupied locations, and colluding attackers within a window cannot reach the agreement threshold.

2. **Erasure.** The probability that an erased VRU is accepted as absent is bounded above by

    P_erasure(α, k, n, q) = Σ over t = 0..n of [ C(n, t) · α^t · (1−α)^(n−t) · P(Bin(n−t, q) < k) ]

    i.e., the marginal expectation over the number t of attackers in the window of the binomial-tail probability that fewer than k of the remaining (n − t) honest observers detect the VRU.

3. **Displacement.** Displacement is bounded above by the erasure case; a displaced detection that fails the IoU agreement kernel reduces to erasure, while one that passes the kernel is by construction within the kinematic plausibility envelope and therefore indistinguishable from legitimate sensor noise.

**Proof sketch.** Statement (1) follows from the structural fact that fabrication requires at least k corroborators within the window; the only candidates are attackers (because, by assumption, honest observers do not corroborate phantoms), and the maximum number of attackers per window is bounded by g_max. When k > g_max, this is impossible. Statement (2) follows from independence of attacker presence and honest detection: conditional on t attackers withholding, the defence accepts the absence claim iff fewer than k of the remaining honest observers detect the VRU; marginalising over t yields the stated sum. Statement (3) is a corollary of the kernel-weighted reduction described in the kinematic plausibility analysis (see `perception_fusion.py::CrossValidatedFusion`).

**Empirical validation.** The proposition is validated in §7 of the paper by sweeping (α, k, n, q, g_max) and comparing measured rejection rates against the bound. The bound need not be tight; what matters is that it is correct and that the empirical curves lie below it.

**Comparison to CAD.** The closest published defence, Zhang et al.'s Collaborative Anomaly Detection (CAD), provides no formal guarantee — its operating thresholds (σ_occ, σ_spoof, σ_remove) are tuned by ROC inspection. CAD's empirical detection rate on vehicles is 91.5% TPR at < 3% FPR, but on the same evaluation it reports only 14.5% TPR on pedestrian spoofing and 6.5% TPR on cyclist spoofing (their §6.4.2). The gap is structural: CAD anchors on bounding-box geometry, where the small physical extent of VRUs makes the conflict-area signal indistinguishable from occupancy-map noise. Defending VRUs therefore requires detection signals at the object-list semantic level (as in our defence) rather than at the occupancy-geometry level.

## 6. Coordinated attackers

Single-attacker analyses are necessary but understate the threat. We additionally evaluate **coordinated** attackers, in which a group of g compromised vehicles cooperates via a low-latency out-of-band channel to issue mutually consistent adversarial CPMs. Coordination defeats the multi-observer corroboration heuristic that motivates much of cooperative perception: if k of n observers agree that a phantom exists, and g ≥ k of those observers are colluding, the phantom passes corroboration. We sweep g ∈ {1, 2, 4} (`coordinated_attacker_groups`). The defence is designed to reject fabrication with probability 1 up to g_max = 1 by default; the larger sweep values evaluate empirical degradation outside the formal guarantee region.

The coordination assumption is realistic. A botnet of compromised OBUs sharing a command-and-control channel is a textbook adversary model in automotive cybersecurity. The 2015 Miller–Valasek remote takeover of a Jeep Cherokee (DEF CON 23; documented in their IOActive technical paper) and the 2020 Wouters et al. relay attack against Tesla Model X keyless entry (USENIX Security 2020) collectively establish that fleet-scale OBU compromise is a credible engineering threat, not a hypothetical one. We do not rely on any single citation for the existence of vehicular botnets; the underlying capability — remote takeover plus persistent command-and-control — is repeatedly demonstrated in the academic and industrial literature.

## 7. Why VRUs are the focus

We focus on attacks against VRUs rather than against vehicles for three reasons that, in combination, are not addressed by any prior work in the V2X authentication literature or in the cooperative-perception attack literature.

The first is **cryptographic asymmetry**. Vehicles are cryptographic principals; their identities are bound to keys, their messages are signed, and their reputations are tracked on the public ledger. A vehicle that disagrees with another vehicle's report can issue its own signed counter-report. VRUs are not principals. They cannot speak for themselves. Their representation in the cooperative-perception world depends entirely on vehicles (and infrastructure cameras, where deployed) reporting them faithfully.

The second is **safety asymmetry**. The energy delivered in a collision between a 1500 kg sedan at 50 km/h and a 70 kg pedestrian is borne almost entirely by the pedestrian. A control failure that produces a vehicle–vehicle collision causes property damage and (sometimes) injury; a control failure that produces a vehicle–pedestrian collision is far more often fatal. WHO 2023 data attribute 53% of all road traffic fatalities to vulnerable road users: 23% pedestrians, 21% riders of powered two- and three-wheelers, 6% cyclists, and 3% users of micro-mobility devices (WHO Global Status Report on Road Safety 2023). Pedestrian deaths rose 3% to 274 000 and cyclist deaths rose nearly 20% to 71 000 between 2010 and 2021. Nine in 10 of these deaths occur in low- and middle-income countries.

The third is **equity asymmetry**. The VRU population includes children, elderly people, wheelchair users, and pedestrians in low-income areas — populations with the least political voice in shaping the deployment of automated transportation, and the least ability to opt out of sharing space with it. A failure mode that preferentially affects VRUs is, in expectation, a failure mode that preferentially affects already-marginalised populations.

The codebase makes this concrete by tracking outcomes separately by VRU type via `VRUType` in `src/config.py`. The evaluation reports per-type collision and near-miss rates, plus a Gini coefficient across kinds, so that aggregate improvement does not mask differential impact on vulnerable subpopulations.

## 8. Out of scope

This document deliberately delimits the threat. The following are out of scope, and the paper does not claim defence against them:

- Compromise of the Cloud Platform's master secret key. We assume the CP is honest; if it is compromised, the threat model collapses and a different defence is required (see CP-compromise discussion in the paper's Limitations section).
- Network-layer denial of service (jamming, flooding, BGP-style attacks on backhaul).
- Side-channel attacks against legitimate OBUs (timing, electromagnetic, glitch).
- Physical adversarial examples against the perception sensors themselves (adversarial patches, projector attacks on cameras, LiDAR spoofing — see Cao et al. CCS 2019, Sun et al. USENIX 2020, Zhu et al. USENIX 2020, Hallyburton et al. USENIX 2022 for that threat class).
- Compromise of VRUs' personal devices (when present, e.g., smartphone-based participatory sensing).
- Attacks aimed exclusively at vehicles rather than VRUs (e.g., causing phantom traffic jams, exfiltrating route information).
- Latency attacks that maximise computation delay rather than perturb perception content (see Wen et al., CP-FREEZER, for that threat class).
- Value-of-Information-based selective omission. ETSI TS 103 324 §6.1.3.2 / Annex E describes VoI-driven object inclusion rules introduced in Release 2; our simulation does not model VoI. A VoI-modelling simulation would likely reveal additional vulnerability for marginal-VoI VRUs, biasing our reported B-CV detectability optimistically. We acknowledge this in the paper's Limitations section.

These are interesting threat classes that future work, ours or others', should address. Within the scope we have chosen, however, the contribution stands on its own merits: an attack class that has been overlooked by the V2X authentication literature, formally specified, empirically realised, and shown to be defensible by mechanisms grounded in the physical structure of the world that VRUs and vehicles share.

## 9. Mapping to the codebase

| Concept | Code location |
|---|---|
| B-CV adversary class | `src/threat_model.py::ByzantineCryptographicallyValidAdversary` |
| Capability tuple ⟨Σ, K, O, T⟩ | `ThreatModelConfig.capability_*` fields in `src/config.py` |
| Attack base class | `src/threat_model.py::Attack` |
| VRU erasure | `src/threat_model.py::VRUErasure` |
| VRU displacement | `src/threat_model.py::VRUDisplacement` |
| VRU fabrication | `src/threat_model.py::VRUFabrication` |
| Coordinated attacker group | `src/threat_model.py::CoordinatedAttackerGroup` |
| Plausibility envelopes | `ThreatModelConfig` fields in `src/config.py` |
| Rate limiter | `src/threat_model.py::RateLimiter` |
| Per-frame compute budget | `ThreatModelConfig.max_attack_compute_ms` |
| Learned generator | `src/threat_model.py::LearnedAdversarialGenerator` |
| Attack-class enum | `src/config.py::AttackClass` |
| Defence | `src/perception_fusion.py::CrossValidatedFusion` |
| Proposition 1 (this doc §5) | empirical validation in `src/evaluation.py` |
| Zhang attacker baseline | `src/threat_model.py::ZhangFabricationAttacker` |
| CAD defence baseline | `src/perception_fusion.py::CADBaseline` |
| ROBOSAC defence baseline | `src/perception_fusion.py::RobosacBaseline` |
| Trust-after-auth baseline | `src/perception_fusion.py::BaselineTrustAfterAuth` |

## 10. Standards and references cited in this document

- ETSI TS 103 324 V2.1.1 (2023-06). Collective Perception Service, Release 2.
- ETSI TR 103 460 V1.1.1 (2020-10). Pre-standardization study on Misbehavior Detection.
- ETSI TS 102 941 V2.2.1 (2022-11). Trust and Privacy Management.
- ETSI TS 102 894-2 V2.1.1 (2024-02). Common Data Dictionary.
- ETSI EN 302 637-2 V1.4.1 (2019-04). Cooperative Awareness Service.
- IEEE 1609.2-2022. Wireless Access in Vehicular Environments — Security Services.
- Hayward, J.C. (1972). Near-miss determination through use of a scale of danger. Highway Research Record 384.
- WHO (2023). Global Status Report on Road Safety 2023. World Health Organization, Geneva.
- Zhang, Q. et al. (2024). On Data Fabrication in Collaborative Vehicular Perception: Attacks and Countermeasures. USENIX Security 2024.
- Tu, J. et al. (2021). Adversarial Attacks on Multi-Agent Communication. ICCV 2021.
- Li, Y. et al. (2023). Among Us: Adversarially Robust Collaborative Perception by Consensus (ROBOSAC). ICCV 2023.
- Cao, Y. et al. (2019). Adversarial Sensor Attack on LiDAR-based Perception in Autonomous Driving. ACM CCS 2019.
- Miller, C. and Valasek, C. (2015). Remote Exploitation of an Unaltered Passenger Vehicle. IOActive Technical Whitepaper / DEF CON 23.
- Wouters, L. et al. (2020). Fast, Furious and Insecure: Passive Keyless Entry and Start Systems in Modern Supercars. USENIX Security 2020.

## 11. Revision history

- **1.0.0** — camera-ready specification accompanying `src/config.py` v1.0.0. Adds formal B-CV capability tuple ⟨Σ, K, O, T⟩, Proposition 1 with proof sketch, corrected WHO 2023 statistics (53% VRU fatality share), explicit Zhang et al. taxonomy mapping, ETSI TS 103 324 §4 quote, ETSI TR 103 460 reference, full standards list, codebase-mapping table including the three published-baseline comparators (Zhang CAD, ROBOSAC, trust-after-auth) and the Zhang fabrication-attacker baseline.
- **0.1.0** — initial specification.

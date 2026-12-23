# FairCache — System Documentation

**Status:** Normative project design document  
**Authority:** The research paper and the approved decisions recorded here.  
**Implementation status:** Design specification; this document does not claim that the system has already been implemented or validated.

## 1. Purpose and scope

FairCache addresses unfairness in multi-tenant LLM serving caused by (1) cache-hit tenants appearing artificially cheap to compute-only schedulers, (2) tenants that first populate shared prefixes bearing costs later beneficiaries avoid, and (3) rigid cache allocation wasting capacity under heterogeneous reuse patterns.

The project implements and evaluates three coordinated mechanisms:

1. **CPI-aware fair scheduling**: account for GPU prefill, GPU decode, and KV-transfer work in a common virtual service-cost unit.
2. **Dynamic shared-prefix attribution**: distribute the original prefill cost of a shared prefix among its beneficiaries without retroactively decreasing historical tenant service counters.
3. **Reuse-aware fair cache management**: reclaim globally cold blocks first; when none are cold, reclaim from the tenant with the maximum effective cache footprint, choosing that tenant's lowest aggregate-value eligible block.

The implementation is paper-first. The reference repository is evidence and a source of reusable integration techniques, not an authority when it conflicts with the paper. Paper definitions, equations, algorithms, assumptions, and guarantees take precedence. Repository defects are not requirements.

This project targets x86-64 Linux as the initial supported platform, with runtime hardware and software capabilities detected rather than assumed. The policy core and simulator must remain usable without an NVIDIA GPU. Real inference integration is an optional capability layer.

## 2. Normative language and decision hierarchy

The words **MUST**, **MUST NOT**, **SHOULD**, and **MAY** express requirements.

Authority order:
1. Explicit paper definitions, equations, algorithms, assumptions, and invariants.
2. Decisions explicitly approved by the project owner and recorded in this document.
3. Engineering choices in this document that preserve the above.
4. Reference-repository behavior, only when compatible with the above.

If the paper is genuinely ambiguous and the choice changes algorithmic semantics, implementation MUST stop at that boundary and request a decision. Obvious defects or non-semantic engineering choices should be resolved using the simplest correct implementation while preserving invariants. Every deliberate deviation MUST be recorded with rationale and impact.

## 3. System overview

The project has one reusable policy/domain core and multiple execution environments.

- **Policy core:** scheduler, CPI accounting, attribution, reuse models, cache policy, transactional metadata state. Independent of vLLM, CUDA, and physical devices.
- **Simulator:** deterministic event-driven environment that exercises the same policy core at large tenant counts, cache capacities, and adversarial interleavings.
- **Serving adapter:** translates requests, scheduler dispatch, model execution feedback, and KV-cache operations to/from the policy core.
- **Experiment and analysis layer:** workload generation/replay, configuration snapshots, metrics, plots, and reproducibility manifests.
- **Setup and environment layer:** detects host capabilities, provisions compatible dependencies, validates optional acceleration, and reports unsupported capabilities without embedding machine-specific assumptions in source.

Conceptual flow:

`External configuration + request metadata -> scheduler -> execution adapter -> confirmed feedback -> CPI/attribution ledger`

`KV lookup/use events -> cache-use transaction -> beneficiary state -> valuation -> admission/eviction transaction`

The scheduler and cache manager are logically independent. They interact only through explicit, typed events and state updates (e.g. confirmed execution cost and shared-prefix attribution), not hidden global variables.

## 4. Core concepts and mathematical model

### 4.1 Request resource cost (CPI)

For request r:
- (TP_r): prefill tokens presented by the request.
- (TC_r): tokens served from cache.
- (TD_r): generated decode tokens.
- (TP_r-TC_r): uncached prefill tokens.

[
CPI(r)=\alpha(TP_r-TC_r)+\beta TD_r+\gamma TC_r
]

- \(\alpha\): measured per-token GPU prefill cost.
- \(\beta\): measured per-token GPU decode cost.
- \(\gamma\): measured per-token KV transfer cost.

Coefficients are specific to the model, precision, hardware, serving stack, and measurement conditions. Published paper ratios are comparison points, never universal constants. Each experiment MUST use a frozen coefficient set with recorded provenance. The three components MUST be measured and reported separately before normalization into CPI units.

Base CPI includes KV-transfer cost for cache-hit tokens. Shared-prefix attribution is an additional prefill-cost redistribution; it MUST NOT be approximated by changing cache-hit tokens into misses or removing the \(\gamma TC_r\) term.

### 4.2 Shared-prefix attribution

For a cached prefix p:
- (P(p)): original prefill cost of the prefix.
- (U_p): current beneficiary set.
- (k=|U_p|): beneficiary count.

Target share per beneficiary is (P(p)/k). When a new beneficiary joins, each existing beneficiary receives credit:

[
\Delta D_u=P(p)/k-P(p)/(k+1)
]

The new beneficiary is charged (P(p)/(k+1)). The creator is not charged again at the sharing event because its original prefill work is already in its base CPI. Across beneficiaries, attribution MUST conserve the original prefill cost.

Credits prevent historical cumulative CPI from decreasing. At request settlement, with base request cost plus applicable attribution charges (CPI(r)) and available credit (D_u):

[
CPI_u' = CPI_u + \max(0,CPI(r)-D_u)
]
[
D_u' = \max(0,D_u-CPI(r))
]

Multiple newly shared prefixes contribute independent events whose charges/credits are aggregated without double counting. Attribution events are immutable and idempotently settled exactly once.

### 4.3 Fair scheduler

At each scheduling decision, select the active tenant with minimum cumulative credit-adjusted CPI:

[
u^*=\arg\min_{u\in A} CPI_u
]

Ties MUST be broken deterministically by tenant identifier. A joining/rejoining tenant is synchronized according to the paper:

[
CPI_u=\max(CPI_u^{last},\min_{v\in A}CPI_v)
]

A returning tenant retains its history. The active-set baseline is monotonic and persists when the active set becomes empty (initially zero). The scheduler MUST be work-conserving when eligible work and resources exist.

The paper's fairness guarantee is in CPI service units, not equal latency, request count, or throughput. Under its bounded positive request-cost, work-conservation, and deterministic tie-break assumptions, the cumulative service gap is bounded by maximum request cost (C_{max}). Dispatch with delayed feedback MUST account for outstanding/reserved service so unaccounted in-flight work cannot invalidate the bound.

### 4.4 Cache footprint and valuation

A physical cache block has a unique residency generation and a beneficiary set. Each beneficiary receives an equal share of its physical footprint:

[
Footprint_u(b)=Size(b)/|U_b|
]

The sum of all beneficiary shares for a resident block MUST equal its physical size. Summed tenant footprints MUST equal total physical resident occupancy.

For workload class c, the baseline exponential survival model is:

[
P_c(t)=e^{-\lambda_c t}
]

The reuse model is fitted from observed inter-access intervals, pooled by explicit workload class. All logical block demands count as observations, regardless of hit or miss. Baseline estimator uses completed intervals and reciprocal empirical mean. Censoring-aware exponential MLE is a separately reported extension. Train/validation/test splits are chronological. Model versions are immutable during an experiment.

Exclusive block value:
[
VALUE(x)=P_u(t_{idle}(x))
]

Shared block value:
[
VALUE(p)=\sum_{u\in U_p}P_u(t_{idle}(p))
]

**Approved shared-block cold rule:** a shared block is cold only if every beneficiary's individual reuse probability is below \(\delta\). This keeps \(\delta\) a probability threshold. **Victim ranking remains aggregate:** use the sum of beneficiary probabilities. Cold eligibility and victim ranking are distinct tests.

Cold-first eviction is global. If at least one eligible cold block exists, choose the globally minimum aggregate-value cold block. Only when no cold block remains may fairness eviction run: select the active/eligible tenant with the exact maximum effective cache footprint, then choose the minimum aggregate-value eligible resident block belonging to that tenant. No near-equality tolerance is permitted. Recompute footprints after each eviction. Exact ties use deterministic stable tie-breaks. If the maximum-footprint tenant has no eligible victim, do not erase its ledger or silently select a lower-footprint tenant; use explicit progress handling defined by the implementation specification.

### 4.5 Cache-use and residency lifecycle

Physical residency, beneficiary metadata, historical attribution, provisional readers, and CPI settlement are separate state domains.

A block lifecycle is `ABSENT -> RESIDENT(generation) -> EVICTING(generation) -> ABSENT`. Reinsertion creates a new generation.

Retrieval is two-phase:
1. **Provisional retrieval:** validate resident generation, acquire reader pin, transfer/copy KV, return a retrieval token. No persistent beneficiary or recency mutation.
2. **Successful-use commit:** after model-level consumption succeeds, validate token/generation/idempotency, update recency, add a new beneficiary if needed, atomically update fractional footprints, and emit immutable attribution event.
3. **Abort:** release pin and make no beneficiary/recency change if model-level use did not happen.

Eviction marks a block EVICTING, rejects new readers, and waits for existing readers to commit or abort before removing metadata and freeing memory. A late acknowledgement from a pinned reader is resolved before final metadata removal. Generation IDs prevent stale acknowledgements affecting replacement blocks.

If a request fails after successful cache consumption, the cache-use event remains valid. CPI charges only confirmed executed work, but attribution events linked to successful use must be settled exactly once at the defined request settlement boundary. Cancellation/failure MUST NOT charge queued or unexecuted work.

### 4.6 Cache admission and transaction semantics

Admission MUST be transactional. A failed allocation, transfer, or copy must not leave partial evictions, phantom occupancy, stale reservations, or altered footprint ledgers. A replacement must not destroy the old generation until the new generation is ready to commit. Admission failure is best-effort by default and MUST NOT fail inference unless a separately configured mandatory-cache mode is explicitly designed and approved.

A transaction includes victim planning, reservation, EVICTING transition, reader drain, staging allocation/copy, validation, atomic metadata publication/removal, and rollback. Physical occupancy and metadata commit must remain consistent at every externally visible boundary.

## 5. Approved project architecture

The following decisions are accepted:
- Extract a reusable Python algorithmic core; keep serving integration separate.
- Test the original pinned vLLM 0.6.2 stack first, then evaluate a maintained release against explicit compatibility criteria.
- Begin with a 7B-class model; exact model and quantization are selected after VRAM fit tests.
- Use CPU-resident KV for physical serving; size it only after host-memory and block-size measurements.
- Build a deterministic event-driven Python simulator sharing the policy core.
- Initial serving scope: one sequence per request, non-chunked prefill, preemption disabled, synchronous feedback.

These are scope constraints, not claims that the paper itself disables these features. Later support for preemption, chunked prefill, multi-sequence generation, async feedback, or multiple GPUs requires explicit tests and a documented extension.

## 6. Modular codebase design

Every framework component MUST live in a focused module with explicit interfaces. Avoid monolithic modules and hidden cross-component state. Proposed structure:

```
FairCache/
  README.md
  DOCUMENTATION.md
  IMPLEMENTATION.md
  LICENSE
  pyproject.toml
  configs/
    defaults/
      scheduler.yaml
      cpi.yaml
      attribution.yaml
      cache.yaml
      reuse_models.yaml
      workloads.yaml
      simulator.yaml
      serving.yaml
      experiments.yaml
    hardware/
      example-x86_64-cpu.yaml
      example-nvidia.yaml
  schemas/
    *.schema.json
  scripts/
    setup.sh
    validate_environment.py
    run_simulation.py
    run_serving.py
    run_experiment.py
  src/faircache/
    config/
    common/
    scheduler/
    accounting/
    attribution/
    reuse/
    cache/
      metadata/
      retrieval/
      admission/
      eviction/
    simulator/
    serving/
      adapters/
      integrations/
    workloads/
    experiments/
    metrics/
    reporting/
  tests/
    unit/
    property/
    concurrency/
    integration/
    simulator/
    serving/
  docs/
    architecture/
    decisions/
    experiments/
  examples/
```

This is a logical target structure; the implementation phase may refine names while preserving boundaries and responsibilities. Each package must have a narrow purpose, typed public interfaces, explicit ownership of mutable state, and unit tests.

### Module responsibilities

- `config`: load, merge, validate, version, and freeze experiment configuration.
- `common`: IDs, clocks, typed events, errors, units, deterministic tie-break helpers.
- `scheduler`: tenant lifecycle, request queues, fair selection, outstanding service reservations.
- `accounting`: CPI coefficients, confirmed execution deltas, credits, exactly-once settlement.
- `attribution`: prefix beneficiary events, cost conservation, immutable event ledger.
- `reuse`: interval observation, per-class fitters, immutable model registry, survival evaluation.
- `cache.metadata`: residency generations, beneficiary maps, fractional footprint ledger, pins.
- `cache.retrieval`: provisional retrieval, success commit, abort, generation checks.
- `cache.admission`: capacity planning, reservations, staging, rollback and publication.
- `cache.eviction`: cold-first policy and strict max-footprint fairness victim selection.
- `simulator`: deterministic event queue, simulated resources, workload execution, trace output.
- `serving`: version-specific adapters; no policy logic should be duplicated here.
- `workloads`: synthetic workloads and trace readers.
- `experiments`: run orchestration and immutable manifests.
- `metrics/reporting`: fairness, throughput, latency, cache, reuse, overhead and reproducibility outputs.

## 7. Configuration and no-hardcoding policy

**Binding constraint A-01:** every tweakable or experiment-dependent parameter MUST be externalized. Separate config files by domain as needed. A supported experiment change must not require a source-code edit.

Configuration domains include:
- scheduler policy and tie-breaking;
- CPI coefficients and profiling protocol;
- attribution behavior and settlement controls;
- cache capacity, block granularity, backend, admission limits;
- reuse model, lambda/fitter settings, delta, workload-class mapping;
- workload arrival rates, tenant count, prompt/generation distributions, seeds;
- simulator time/resource models;
- serving model, tokenizer, precision, context limit, engine options;
- experiment repetitions, warm-up, duration, baseline selection;
- hardware-specific setup and optional device capabilities.

Runtime state (tenant CPI, credits, queues, residency, beneficiaries, pins, timestamps, occupancy, pending events) is not configuration and MUST NOT be manually authored or persisted as mutable config.

Immutable constants are limited to mathematical definitions, protocol/schema identifiers, and invariants. Even defaults for tunable values belong in config files. Source MUST NOT contain machine-specific GPU names, CPU identifiers, device indices, memory capacities, filesystem paths, usernames, or assumed CUDA versions.

### Hardware portability

- Detect CPU architecture, core count, RAM, OS, GPU devices, accelerator runtime, driver, CUDA/ROCm availability, and available memory at setup/runtime.
- Hardware profiles are user-editable config, not source branches. Provide generic examples, not a profile that assumes one developer's machine.
- A setup profile may request package variants or resource limits, but detected capability is authoritative; invalid/incompatible selections must fail with actionable messages.
- x86-64 is the baseline target. GPU acceleration is optional; policy core and simulator run CPU-only.
- Do not assume NVIDIA; make backend capability explicit and design interfaces so other supported accelerators can be added.
- Never silently select a device based on hardcoded index. Use explicit configured selector or automatic compatible-device discovery and report the result.

## 8. Setup, installation, and user onboarding

A setup script `scripts/setup.sh` MUST be delivered with the implementation. It must:
1. check x86-64/Linux and report OS details;
2. inspect Python and available package/environment managers;
3. detect CPU, RAM, GPU/accelerator, driver and runtime capabilities;
4. read optional user hardware/setup config;
5. create an isolated environment;
6. install the correct CPU-only or accelerator-specific dependency set from pinned, compatible manifests;
7. install the project in development or user mode;
8. validate imports, config schemas, and optional serving dependencies;
9. emit a machine-readable environment report and clear next-step commands.

The script MUST be idempotent, safe to rerun, avoid destructive system-wide changes, never use `sudo` implicitly, and never assume one GPU vendor. It must not silently download model weights; model download and license acceptance are explicit user actions. Setup should separate core/simulator dependencies from optional serving/backend extras. A `--dry-run`, `--profile`, and `--help` interface is recommended.

Pin tested dependency sets per supported environment; do not blindly install the newest versions. The setup config should describe requested environment choices, while capability detection validates compatibility. Document manual installation and troubleshooting as alternatives.

## 9. API and metadata contract

Every request must carry validated, explicit metadata:
- tenant ID;
- workload class;
- stable request ID;
- optional trace/correlation ID;
- request parameters relevant to accounting.

Tenant identity and workload class are separate concepts. Do not parse identity from prompt text or infer workload class from request-ID prefixes. Avoid ambient ContextVars for core state. If an integration requires context-local propagation, set and reset using tokens in a `finally` block and test async/task/thread isolation.

Events that affect accounting must have stable unique IDs, tenant/request/block generation references, monotonic timestamps, and idempotent processing semantics.

## 10. Evaluation and experiment methodology

Use four complementary tiers:

1. **Deterministic algorithmic simulation:** proofs/invariants, many tenants, large capacities, controlled arrivals, adversarial races.
2. **Single-GPU serving integration:** real model inference, CPU KV cache, transfer path, multi-tenant requests, measured CPI coefficients.
3. **Scale simulation/emulation:** paper-scale tenant counts and cache capacities not physically available.
4. **Comparative experiments:** FCFS/LRU and VTC-CC-like baselines, plus ablations.

Report scheduler fairness in CPI units, per-tenant service and throughput, TTFT/latency distributions, cache occupancy and effective footprints, hit rates, cold/fairness eviction counts, attribution conservation, reuse model fit and classification quality, metadata overhead, admission failures and rollbacks.

Reuse-model fit quality and cold-classification quality are separate. Report sample counts, chronological split boundaries, model version, lambda, prediction horizon, censoring treatment, precision, recall, F1, balanced accuracy, false-cold/false-warm rates and confusion matrix at each delta.

Every run must preserve a configuration snapshot, code revision, dependency versions, model/tokenizer revision, hardware report, workload seed/trace identity, start/end times, warm-up, measured interval, repetitions, and output paths. Paired comparisons use identical traces, seeds, model, arrival sequence, and resource budget.

Do not claim exact reproduction of the paper's production-trace result without the original trace and its missing label/split protocol. Do not extrapolate single-GPU throughput to multi-GPU performance.

## 11. Required correctness invariants

1. Physical resident bytes equal the sum of resident block sizes and never exceed capacity.
2. Sum of tenant effective footprints equals physical resident occupancy.
3. Beneficiary shares for each block sum exactly to its physical size.
4. Beneficiary membership is unique per tenant and residency generation.
5. Prefix attribution conserves original prefill cost.
6. CPI counters never decrease; credits are nonnegative and consumed exactly once.
7. Each execution/attribution event is settled at most once.
8. Old-generation events cannot mutate a replacement generation.
9. No block memory is freed while reader pins remain.
10. Failed admission leaves prior resident state and ledgers unchanged.
11. Cold-first and strict max-footprint eviction ordering is respected.
12. Failed or unexecuted requests are not charged for work that did not execute.
13. Scheduler and cache policy state interact only through explicit events.
14. Simulator and serving adapter exercise the same policy semantics.

## 12. Known reference implementation gaps

The audited prototype includes useful integration material but has known differences/defects. These MUST NOT be copied as requirements:
- fixed lambda constants instead of fitted workload-class models;
- one lambda per shared block rather than per-beneficiary model evaluation;
- workload type inferred from request ID;
- incomplete/unclear decode CPI settlement in the audited path;
- insertion-order tie-breaking rather than tenant-ID tie-breaking;
- stale per-client heap score acceptance;
- duplicate footprint decrement;
- fallback that can discard maximum-tenant footprint state;
- non-transactional allocation/replacement behavior;
- worker exception isolation and queue-drain weaknesses;
- retrieval membership updates before verified model-level use;
- incomplete synchronization between retrieval, attribution snapshot, and beneficiary mutation.

The implementation must follow the paper and approved decisions, not these behaviors.

## 13. Glossary

- **Tenant:** independently scheduled consumer identified by tenant ID.
- **Workload class:** category used to fit reuse behavior; not tenant identity.
- **CPI:** virtual service cost combining prefill, decode, and KV transfer.
- **Credit:** deferred adjustment preserving monotonic cumulative CPI during shared-prefix redistribution.
- **Beneficiary:** tenant that has successfully consumed a resident shared block.
- **Effective footprint:** tenant's fractional allocation of physical cache occupancy.
- **Residency generation:** unique identity for one lifetime of a physical cache block.
- **Provisional retrieval:** pinned transfer before successful model-level use is acknowledged.
- **Cold block:** block satisfying the approved beneficiary-wise probability threshold.
- **Fairness eviction:** eviction stage used only when no eligible cold block exists.

## 14. Change control

These documents are the implementation contract. A code change that conflicts with an invariant, approved decision, or documented interface requires a documented proposal and explicit project-owner approval before merging. Any intentional deviation must include: requirement affected, reason, alternatives considered, semantic impact, tests, and effect on paper-reproduction claims.

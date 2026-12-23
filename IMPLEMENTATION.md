# FairCache — Implementation Specification

**Status:** Normative implementation guide.  
**Prerequisite:** Read `DOCUMENTATION.md` first.  
**Scope:** This document specifies module contracts, state transitions, algorithms, transactions, test gates, and delivery order. It does not assert that implementation is complete.

## 1. Non-negotiable implementation rules

1. Paper semantics and approved decisions in `DOCUMENTATION.md` are authoritative.
2. Every tweakable parameter is loaded from validated external configuration. No experiment parameter may be hidden in source defaults.
3. Every framework component belongs in a focused module with a narrow interface.
4. The simulator and serving adapter MUST call the same policy core.
5. Mutable state has one explicit owner. No hidden global state or cross-module mutation.
6. All time-based logic uses an injected monotonic clock. Wall-clock time is metadata only.
7. All event processing is idempotent and has stable identifiers.
8. Cache admission and eviction are transactional.
9. All public interfaces use typed request/event/config models and explicit units.
10. No source hardcoding of CPU/GPU model, device index, memory capacity, local path, username, accelerator runtime version, or developer environment.
11. Do not start a later implementation phase until the previous phase's acceptance gates pass.
12. Do not claim paper reproduction where required trace/protocol/hardware evidence is unavailable.

## 2. Repository and module layout

Implement the modular structure described in `DOCUMENTATION.md`. The following package boundaries are mandatory:

- `config`: parsing, schema validation, merge precedence, immutable snapshots.
- `common`: IDs, monotonic clock protocol, typed events, units, errors.
- `accounting`: CPI components, coefficient profiles, execution deltas, tenant counters, credits, exactly-once settlement.
- `attribution`: beneficiary-set changes, immutable attribution events, cost conservation.
- `scheduler`: tenant queues, lifecycle, min-heap selection, outstanding service reservations.
- `reuse`: observation recorder, interval extraction, fitters, model registry, survival functions.
- `cache.metadata`: block generations, residency, beneficiaries, access timestamps, footprint ledger, reader pins.
- `cache.retrieval`: provisional read, transfer, commit-use, abort.
- `cache.eviction`: cold eligibility, aggregate victim ranking, strict max-footprint selection.
- `cache.admission`: reservation, staging, atomic publication, rollback.
- `simulator`: deterministic event engine and simulated adapters.
- `serving`: version-specific serving integration only.
- `workloads`, `experiments`, `metrics`, `reporting`: workload input, orchestration, measurements and outputs.

Avoid circular imports. Domain packages must not import vLLM, CUDA, Torch, or a specific storage backend. Optional serving dependencies are imported only within serving integration modules.

## 3. Configuration contract

### 3.1 Files

Provide separate domain configuration files, at minimum:
- `configs/defaults/scheduler.yaml`
- `configs/defaults/cpi.yaml`
- `configs/defaults/attribution.yaml`
- `configs/defaults/cache.yaml`
- `configs/defaults/reuse_models.yaml`
- `configs/defaults/workloads.yaml`
- `configs/defaults/simulator.yaml`
- `configs/defaults/serving.yaml`
- `configs/defaults/experiments.yaml`
- `configs/hardware/*.yaml` as generic examples only.

Provide JSON Schema (or equivalent strict schemas) under `schemas/`. Each key must have type, unit where relevant, range/enum, default source, and description. Reject unknown keys unless a documented extension namespace is used. Validate cross-field constraints.

### 3.2 Merge precedence

Use explicit precedence:
1. packaged domain defaults;
2. selected user hardware profile;
3. selected experiment profile;
4. explicit CLI overrides.

Persist the fully resolved immutable configuration snapshot with every run. CLI overrides must be echoed in the manifest. Never mutate a config object after a run starts.

### 3.3 Validation

Reject invalid configurations before loading a model or allocating cache:
- `alpha,beta,gamma > 0`, finite;
- `lambda > 0`, finite;
- `0 < delta < 1`;
- positive block size/capacity and valid alignment;
- supported device/backend combinations;
- valid tenant/workload-class mappings;
- valid warm-up/duration/repetition counts;
- no contradictory scheduler/serving settings.

Capacity must be expressed with explicit units (bytes, GiB, blocks). Avoid ambiguous bare numbers. Time units must be explicit and converted at boundaries.

### 3.4 Hardware profile and detection

The setup tool detects architecture, OS, CPU topology, RAM, accelerators, driver/runtime, and available device memory. Profiles describe user-requested package/device choices and resource budgets; they do not override actual detected capabilities. Provide generic CPU-only and optional NVIDIA examples. Do not ship a profile that assumes the developer's hardware.

## 4. Typed domain interfaces

Use dataclasses or equivalent immutable typed records. Interface names below are conceptual contracts; implementation may refine names without changing semantics.

### 4.1 IDs and event envelope

Every event carries:
- globally unique `event_id`;
- `event_type` and schema version;
- monotonic `occurred_at`;
- `tenant_id` when applicable;
- `request_id` when applicable;
- `block_id` and `residency_generation` when applicable;
- source component and correlation/causation IDs.

Deduplication must be persistent for the duration of the run. Reprocessing the same ID is a no-op returning the original outcome. Reject events referencing stale generations.

### 4.2 Request metadata

`RequestContext` contains validated tenant ID, workload class, request ID, trace ID, and request attributes required by policy. Tenant identity and workload class are separate. Never infer either from prompt content or request ID naming.

### 4.3 Execution feedback

`ExecutionDelta` reports confirmed incremental prefill tokens, decode tokens, cache-hit/transfer tokens, measured transfer bytes/time if collected, and a unique execution-step ID. Deltas are monotonic, attributable to one request, and deduplicated. Only confirmed executed work is charged. The initial synchronous baseline may settle at request completion, but must preserve the sum of confirmed deltas.

## 5. CPI accounting implementation

### 5.1 Coefficients and calibration

Implement a `CpiProfile` immutable record with alpha, beta, gamma, units, model/precision identity, hardware/runtime identity, measurement protocol, timestamp, sample statistics, and profile version.

Calibration must:
1. warm up the model/runtime;
2. isolate prefill, decode, and KV transfer measurements;
3. vary representative token lengths and batch conditions;
4. repeat measurements and report distributions/uncertainty;
5. estimate per-token coefficients under a documented fitting method;
6. validate predicted cost against held-out serving measurements;
7. freeze profile for experiment duration.

Do not use one global coefficient profile for all models/hardware. A simulation-only profile must be labelled synthetic.

### 5.2 Base cost

For each request:
`base_cpi = alpha * uncached_prefill_tokens + beta * confirmed_decode_tokens + gamma * cache_hit_tokens`.

Count actual token quantities, not number of requests or dispatches. If the serving engine reports block/token deltas, convert exactly once to the canonical token unit. Handle partial final chunks without charging padded logical tokens as executed prefill; physical occupancy remains full block size.

### 5.3 Credits and settlement

Maintain per tenant:
- monotonic cumulative CPI;
- nonnegative pending credit;
- active/inactive lifecycle and last cumulative CPI;
- outstanding reserved CPI if asynchronous dispatch is enabled.

At settlement:
`charge = max(0, request_total_cpi - available_credit)`;
`new_credit = max(0, available_credit - request_total_cpi)`;
`cumulative_cpi += charge`.

Use a transaction to apply attribution charges/credits and request settlement consistently. A request may settle once. Repeated completion/callbacks must not duplicate CPI.

The initial baseline disables preemption and uses synchronous feedback. Later preemption support must charge confirmed recomputation work; it cannot silently exempt executed work.

## 6. Dynamic shared-prefix attribution

### 6.1 Prefix identity

A prefix block identity must include model/tokenizer identity, KV format/layout, relevant parallelism/rank namespace, and exact token-prefix identity. Prefix matching is exact and contiguous unless a separately specified feature extends it. Never conflate blocks across incompatible model/KV namespaces.

### 6.2 Beneficiary commit algorithm

For successful use of resident block generation b by tenant u:
1. Validate retrieval token, generation, and idempotency key.
2. Read authoritative beneficiary set U.
3. If u already belongs to U, update only its last-successful-use time.
4. Otherwise let k=|U|. Require valid original prefill-cost basis P(b). Calculate existing beneficiary credits P(b)/k - P(b)/(k+1), and new beneficiary attribution P(b)/(k+1).
5. Update beneficiary membership, fractional footprint shares, recency, and immutable attribution event atomically.
6. Verify cost conservation and footprint invariants before commit.

A block with no prior beneficiary (newly inserted by its creator) has creator attribution initialized consistently with original prefill work. Do not generate a second creator charge when another tenant joins.

### 6.3 Multiple/partial prefix hits

Process each successfully consumed physical chunk independently. The event records the exact chunk, logical token span, physical block size, represented original prefill work, beneficiary denominator, old beneficiary IDs, and resulting credits/charge. Aggregate per-request settlement without losing per-block auditability.

Do not charge padding as prefill work. Do not reduce cache-hit transfer cost. Do not double count overlapping prefix spans: normalize retrieved spans into a disjoint token/block accounting representation before creating attribution events. If source execution feedback cannot distinguish represented prefill work unambiguously, fail closed for attribution and record a diagnostic; do not guess.

### 6.4 Failure and cancellation

A successful model-level cache consumption is a permanent cache-use event even if the request later fails. Its attribution event remains and settles exactly once. An abort before model-level use changes neither beneficiary membership nor recency. CPI charges only confirmed executed work; queued/unexecuted work is free.

## 7. Scheduler implementation

### 7.1 Tenant state

Maintain one scheduler-owned record per tenant with request deque, cumulative CPI, credit, last CPI, active flag, outstanding reserved service, and deterministic tie-break key. Tenant ID ordering must be stable and explicit.

### 7.2 Heap correctness

Use a min-heap keyed by (effective service score, tenant ID, revision). Increment revision whenever a tenant score/active state changes. On pop, discard stale revisions. Never rely on dictionary insertion order. Rebuild heap when stale-entry growth crosses a configurable threshold.

### 7.3 Tenant lifecycle

On first activation/rejoin, synchronize:
`CPI_u = max(CPI_u_last, active_min_CPI)`.
Preserve historical score on idle/cancel. Active set membership is separate from tenant history. Maintain monotonic active baseline when no tenants are active.

### 7.4 Dispatch and feedback

Select the eligible active tenant with minimum effective CPI. Dispatch one scheduling unit according to the approved initial serving profile. When feedback is synchronous, settle before the next selection. If later async execution allows multiple outstanding requests, reserve their conservative CPI before dispatch or otherwise account for outstanding service in the selection key. Never let delayed feedback create unbounded fairness overshoot.

The scheduler must remain work-conserving when there is runnable work and execution capacity.

## 8. Reuse-model implementation

### 8.1 Observation event

An observation represents a logical demand/access to a prefix block, regardless of hit or miss. Record block/prefix identity, tenant, workload class, monotonic timestamp, demand outcome, and trace/run ID. Do not use only cache hits as observations.

### 8.2 Inter-access intervals

Maintain last observed demand per logical block and workload class/tenant semantics as specified by the selected pooling rule. When a subsequent demand occurs, emit a completed interval. Ensure events from different logical blocks are not mixed. Workload class is explicit metadata.

### 8.3 Baseline fitter

For each workload class, estimate exponential lambda as reciprocal mean completed interval:
`lambda = 1 / mean(intervals)`.
Handle empty, singleton, zero, and invalid samples explicitly; no silent magic fallback. Sparse-class policy must be configured (e.g. fail, pool to declared parent class, or use explicitly labelled fallback). The selected policy is frozen and reported.

Censoring-aware exponential MLE is an optional separately named fitter and must not replace baseline silently. Chronological train/validation/test partitions prevent future leakage. Model versions are immutable for the duration of a run.

### 8.4 Value and cold predicate

For tenant u and block b:
`p_u = exp(-lambda[class(u)] * idle_age_u)`.
Exclusive VALUE is p_u. Shared VALUE is sum of p_u over all beneficiaries. Shared block is cold iff every beneficiary's p_u is strictly below delta. Equality behavior must be defined consistently as not cold when p_u == delta. Victim ranking uses aggregate VALUE. Use monotonic time.

## 9. Cache metadata and footprint ledger

Each resident block record includes:
- key and generation;
- physical size in bytes and logical token span;
- original prefill-cost basis;
- resident state;
- beneficiary -> last-use timestamp map;
- workload class/model version per beneficiary;
- aggregate and per-beneficiary valuation inputs;
- reader pin count/tokens;
- revision for heap invalidation.

The footprint ledger is derived from resident blocks and beneficiary sets. On beneficiary add, recompute each share from block size/(new beneficiary count) and apply exact deltas. On eviction, subtract each current share once. No component may independently decrement the same ledger. Provide a slow invariant checker used in tests/debug mode.

## 10. Retrieval, pinning, and eviction concurrency

### 10.1 Provisional retrieval

Under metadata lock:
1. Verify state RESIDENT and generation matches.
2. Register unique reader pin.
3. Capture immutable retrieval snapshot (generation, old beneficiaries, key, storage handle).
4. Release metadata lock and perform transfer.

On transfer failure, release pin through abort path. A retrieval token is single-use.

### 10.2 Successful-use acknowledgement

After model-level consumption:
1. Mark token commit-pending/successful.
2. Acquire metadata transaction lock.
3. Validate generation and pin.
4. Apply beneficiary/recency/attribution transaction.
5. Mark token committed and release pin atomically with transaction.

### 10.3 Eviction

Transition RESIDENT -> EVICTING under lock; prevent new pins. Wait for all existing tokens to commit or abort. Then re-evaluate victim validity/policy if metadata revisions changed; remove footprint shares and metadata once; free storage; mark ABSENT. Timeout/failure must not free memory with pins outstanding. A blocked victim may be skipped only under an explicit progress policy that preserves strict maximum-tenant semantics and is observable.

### 10.4 Deadlock discipline

Define one lock acquisition order and document it. Never wait for reader completion while holding a lock needed by commit/abort. Use condition variables/futures with bounded shutdown behavior. Test every interleaving with deterministic barriers.

## 11. Transactional cache admission

Admission sequence:
1. Validate key, generation, size, capacity and backend.
2. Build a pure victim plan from a consistent metadata revision.
3. Reserve target capacity and mark selected victims EVICTING; reject conflicting operations.
4. Drain victim reader pins.
5. Allocate staging memory and copy/transfer incoming data.
6. Validate copy result, size, key, and reservation revision.
7. Atomically publish new generation, remove victims, update occupancy and footprint ledgers.
8. Release old allocations only after commit.

On any failure before commit:
- release staging allocations;
- restore victim state to RESIDENT;
- cancel reservations;
- preserve old same-key generation;
- restore all metadata/occupancy exactly;
- emit failure metric/event;
- continue worker processing.

If staging allocation cannot coexist with victims, define a safe two-phase slot reuse strategy that does not destroy old contents before replacement is guaranteed. Do not use partial eviction as an implicit fallback. Admission failure is best-effort and does not fail inference by default.

## 12. Eviction algorithm

### 12.1 Cold-first stage

Enumerate eligible resident blocks (not pinned/evicting/protected by active retrieval). Evaluate beneficiary-wise cold predicate. If any eligible cold blocks exist, choose globally minimum aggregate VALUE; deterministic tie-break by stable block identity/generation.

### 12.2 Fairness stage

Only if no eligible cold block exists:
1. Compute exact effective footprint for every active/eligible tenant.
2. Choose tenant with exact maximum footprint; ties resolved by tenant ID.
3. Among eligible resident blocks belonging to that tenant, choose minimum aggregate VALUE; tie-break by stable block identity.
4. Recompute footprints and repeat after each eviction.

Do not use epsilon/tolerance for maximum-footprint equality. Do not delete a tenant footprint ledger when it has no eligible victim. If the exact maximum tenant has no eligible victim, report blocked progress; wait for pins or fail admission/return no-victim according to configured policy. Never silently evict from a lower-footprint tenant.

## 13. Simulator requirements

The simulator is deterministic and event-driven. It must call the same scheduler, accounting, attribution, reuse, and cache policy interfaces as serving.

Configurable simulated dimensions:
- tenant count and arrival/leave processes;
- request arrival patterns, prompt/cache-hit/decode lengths;
- shared-prefix topology and first-use order;
- workload classes and reuse intervals;
- cache capacity, block size and transfer/pre-fill/decode cost profiles;
- event delays and concurrency schedules;
- failure/cancellation/eviction race injection.

Use seeded deterministic random generators. Every event ordering is reproducible from a seed and trace. Provide event stepping, trace export, invariant checks after transactions, and fault injection. Simulator must support paper-scale scenarios (including 100 tenants and cache sizes exceeding physical RAM) without allocating real KV tensors.

## 14. Serving adapter requirements

Keep version-specific imports and translation inside `serving/integrations/<engine_version>/`. Adapter responsibilities:
- validate/attach explicit tenant ID and workload class;
- translate requests into policy request records;
- request scheduler decisions;
- map engine execution deltas to canonical confirmed feedback;
- issue provisional cache retrieval tokens;
- acknowledge successful model-level consumption or abort;
- route cache admission failures as non-fatal diagnostics;
- export metrics.

Do not duplicate scheduling or eviction algorithms inside adapter. Do not patch prompts to carry tenant IDs. Do not infer workload type from request IDs. Any context-local propagation must restore prior values in `finally` and be covered by async/thread tests.

Initial serving mode: single GPU, one sequence/request, non-chunked prefill, preemption disabled, synchronous feedback. Model loading and GPU-specific dependencies are optional extras. CPU-only simulator install must not import these modules.

## 15. Setup script and portability

Implement `scripts/setup.sh` and Python environment validator.

Required options:
- `--help`
- `--dry-run`
- `--profile <path>`
- `--core-only`
- `--serving`
- explicit optional accelerator selection.

Requirements:
- x86-64/Linux validation with actionable unsupported-platform report;
- detect Python, CPU, RAM, accelerator, driver/runtime and free device memory;
- create isolated environment; never mutate system Python;
- select compatible pinned dependency lock/profile;
- idempotent reruns;
- no implicit sudo;
- no model weight download or license acceptance;
- record environment report;
- distinguish required core packages from optional accelerator/serving extras;
- fail clearly when requested hardware profile contradicts detected hardware.

Hardware-specific settings belong in user-editable setup config. Source must remain hardware-neutral.

## 16. Test plan and acceptance gates

No phase is complete until its tests and invariants pass.

### Gate 0 — Configuration and environment
- schemas validate valid/invalid files;
- unknown keys rejected;
- merge precedence deterministic;
- immutable run snapshot;
- setup dry-run and idempotency;
- CPU-only import works without Torch/CUDA/vLLM.

### Gate 1 — Core math/accounting
- CPI components and units;
- coefficient positivity and frozen profile;
- credit equation, monotonic CPI;
- shared-prefix cost conservation for k->k+1;
- multiple prefixes aggregate correctly;
- exactly-once settlement under duplicate events;
- confirmed-only charge on failure/cancel.

### Gate 2 — Scheduler
- minimum CPI tenant selected;
- tenant-ID tie-break;
- join/rejoin synchronization;
- history retained across idle;
- stale heap entries ignored;
- work conservation;
- outstanding reservations prevent feedback-lag overshoot.

### Gate 3 — Reuse models
- interval extraction on synthetic sequences;
- all logical demands included, hits and misses;
- class isolation/pooling;
- lambda estimator exactness;
- chronological splits;
- immutable model versions;
- sparse class and censoring behavior;
- survival values and cold threshold boundary.

### Gate 4 — Cache metadata and eviction
- per-block beneficiary shares sum to physical size;
- global footprint sum equals occupancy;
- aggregate shared VALUE ranking;
- all-beneficiaries-cold rule;
- cold-first global selection;
- strict exact max-footprint tenant selection;
- deterministic ties;
- no fallback to lower tenant when max has no victim;
- heap stale revision rejection;
- repeated evictions maintain exact ledgers.

### Gate 5 — Retrieval/concurrency
- two simultaneous first-use commits serialize and produce correct denominators;
- abort before use leaves membership/recency unchanged;
- successful use followed by request failure retains event;
- EVICTING blocks new pins;
- existing reader commit/abort drains before free;
- stale-generation acknowledgement rejected;
- duplicate token commit idempotent;
- no deadlocks under controlled adversarial schedules.

### Gate 6 — Admission transactions
Inject allocation, copy, validation, and publication failures. Verify:
- prior residents unchanged;
- replacement old generation preserved;
- no phantom occupancy;
- no double decrement;
- reservations released;
- worker continues after one failed item;
- queue drains or reports failures on shutdown.

### Gate 7 — Simulator
- deterministic replay for same seed;
- invariants after every event;
- paper-style 3-tenant shared prefix;
- heterogeneous locality/cache contention;
- delta fairness-efficiency sweep;
- 100-tenant/230GB demand/120GB capacity scale scenario;
- FCFS/LRU and VTC-CC-like comparisons;
- event race/failure fault injection.

### Gate 8 — Real serving
- setup reproducibility;
- model fit within detected VRAM;
- explicit tenant metadata end-to-end;
- CPU cache storage and transfer correctness;
- real prefill/decode/cache-hit feedback;
- coefficient calibration/validation;
- no inference failure on cache admission failure;
- fairness and cache metrics exported;
- compare policy output to simulator for equivalent event trace where possible.

## 17. Implementation order

1. Repository skeleton, packaging, schemas, setup detection.
2. Typed common IDs/events/clock/config.
3. CPI accounting and attribution pure functions.
4. Scheduler and heap.
5. Reuse observation/fitting/model registry.
6. Cache metadata and footprint ledger.
7. Eviction pure policy.
8. Retrieval/pin/commit/abort state machine.
9. Transactional admission backend interface and in-memory backend.
10. Deterministic simulator and paper scenarios.
11. Property/concurrency/fault-injection suite.
12. Reference-stack compatibility experiment.
13. Serving adapter and CPU KV integration.
14. CPI profiling and end-to-end experiments.
15. Documentation/examples/reporting polish.

Do not begin serving integration before the policy core and simulator pass their gates. Do not select a model or cache capacity by guesswork.

## 18. Definition of done

The framework is ready for a research release only when:
- all required gates pass;
- setup works on a clean supported x86-64 Linux machine using documented profiles;
- core/simulator work without GPU dependencies;
- real serving adapter is tested on at least one supported accelerator stack;
- all tunable settings are externalized;
- docs and examples explain the system without requiring source-code archaeology;
- run manifests allow an independent person to reproduce experiments;
- limitations and deviations from the paper are explicit;
- no known correctness invariant is violated.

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
- $TP_r$: prefill tokens presented by the request.
- $TC_r$: tokens served from cache.
- $TD_r$: generated decode tokens.
- $TP_r-TC_r$: uncached prefill tokens.

$$
CPI(r)=\alpha(TP_r-TC_r)+\beta TD_r+\gamma TC_r
$$

- $\alpha$: measured per-token GPU prefill cost.
- $\beta$: measured per-token GPU decode cost.
- $\gamma$: measured per-token KV transfer cost.

Coefficients are specific to the model, precision, hardware, serving stack, and measurement conditions. Published paper ratios are comparison points, never universal constants. Each experiment MUST use a frozen coefficient set with recorded provenance. The three components MUST be measured and reported separately before normalization into CPI units.

Base CPI includes KV-transfer cost for cache-hit tokens. Shared-prefix attribution is an additional prefill-cost redistribution; it MUST NOT be approximated by changing cache-hit tokens into misses or removing the $\gamma·TC_r$ term.

### 4.2 Shared-prefix attribution

For a cached prefix p:
- $P(p)$: original prefill cost of the prefix.
- $U_p$: current beneficiary set.
- $k=|U_p|$: beneficiary count.

Target share per beneficiary is $P(p)/k$. When a new beneficiary joins, each existing beneficiary receives credit:

$$
\Delta D_u=P(p)/k-P(p)/(k+1)
$$

The new beneficiary is charged $P(p)/(k+1)$. The creator is not charged again at the sharing event because its original prefill work is already in its base CPI. Across beneficiaries, attribution MUST conserve the original prefill cost.

Credits prevent historical cumulative CPI from decreasing. At request settlement, with base request cost plus applicable attribution charges $CPI(r)$ and available credit $D_u$:

$$
CPI_u' = CPI_u + \max(0,CPI(r)-D_u)
$$
$$
D_u' = \max(0,D_u-CPI(r))
$$

Multiple newly shared prefixes contribute independent events whose charges/credits are aggregated without double counting. Attribution events are immutable and idempotently settled exactly once.

### 4.3 Fair scheduler

At each scheduling decision, select the active tenant with minimum cumulative credit-adjusted CPI:

$$
u^*=\arg\min_{u\in A} CPI_u
$$

Ties MUST be broken deterministically by tenant identifier. A joining/rejoining tenant is synchronized according to the paper:

$$
CPI_u=\max(CPI_u^{last},\min_{v\in A}CPI_v)
$$

A returning tenant retains its history. The active-set baseline is monotonic and persists when the active set becomes empty (initially zero). The scheduler MUST be work-conserving when eligible work and resources exist.

The paper's fairness guarantee is in CPI service units, not equal latency, request count, or throughput. Under its bounded positive request-cost, work-conservation, and deterministic tie-break assumptions, the cumulative service gap is bounded by maximum request cost (C_{max}). Dispatch with delayed feedback MUST account for outstanding/reserved service so unaccounted in-flight work cannot invalidate the bound.

### 4.4 Cache footprint and valuation

A physical cache block has a unique residency generation and a beneficiary set. Each beneficiary receives an equal share of its physical footprint:

$$
Footprint_u(b)=Size(b)/|U_b|
$$

The sum of all beneficiary shares for a resident block MUST equal its physical size. Summed tenant footprints MUST equal total physical resident occupancy.

For workload class c, the baseline exponential survival model is:

$$
P_c(t)=e^{-\lambda_c t}
$$

The reuse model is fitted from observed inter-access intervals, pooled by explicit workload class. All logical block demands count as observations, regardless of hit or miss. Baseline estimator uses completed intervals and reciprocal empirical mean. Censoring-aware exponential MLE is a separately reported extension. Train/validation/test splits are chronological. Model versions are immutable during an experiment.

Exclusive block value:
$$
VALUE(x)=P_u(t_{idle}(x))
$$

Shared block value:
$$
VALUE(p)=\sum_{u\in U_p}P_u(t_{idle}(p))
$$

**Approved shared-block cold rule:** a shared block is cold only if every beneficiary's individual reuse probability is below $\delta$. This keeps $\delta$ a probability threshold. **Victim ranking remains aggregate:** use the sum of beneficiary probabilities. Cold eligibility and victim ranking are distinct tests.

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

## 15. Completeness audit addendum — formal guarantees, lifecycle, and evaluation reference

This section supplements the core design with research details that must remain visible during implementation. It does not supersede the preceding normative rules.

### 15.1 Beneficiary lifetime is the resident-block lifetime

Beneficiary membership is per physical cached key/block, not a single global set for an entire prompt. The same logical prefix may have different beneficiary sets across its chunks.

On first insertion, the creator is the initial beneficiary. On a successful use by a new tenant, that tenant is added to the block's beneficiary set and all fractional footprint shares are redistributed. Repeated use by an existing beneficiary updates only that beneficiary's recency.

**Membership persists until that physical block is evicted.** Request completion, tenant idleness, cancellation after successful use, or a temporary absence of active requests does not remove the beneficiary. Reinserted content after eviction is a new residency generation with a fresh beneficiary set; historical attribution events from the old generation remain immutable.

This follows Algorithm 1's per-key consumer set updates and absence of a request-completion removal operation. Do not implement inactivity-based or request-scoped beneficiary deletion.

### 15.2 Exact fairness guarantee and assumptions

The scheduler's paper guarantee is:

$$
|CPI_u(t)-CPI_v(t)|\le C_{\max}
$$

for active tenants under the paper's model. Its assumptions must be made explicit in tests and experiment reports:

- Every request has bounded positive CPI: $$0<C_{\min}\le CPI(r)\le C_{\max}<\infty$$.
- The scheduler is work-conserving whenever pending eligible work and resources exist.
- Ties are resolved deterministically.
- The scheduler's accounting corresponds to the service actually dispatched; unaccounted in-flight work must not create unbounded overshoot.

The bound is in credit-adjusted CPI service units. It is not a bound on latency, token throughput, request count, or wall-clock waiting time. If the implementation uses internal incremental execution steps, it must preserve the request-level CPI total; a finer-grained fairness claim requires a separate proof or must be labelled an engineering extension.

### 15.3 Cache fairness theorem and its scope

The cache-side theorem is narrower than a general claim of equal cache allocation. During the fairness-based eviction phase—after no eligible cold block remains—each eviction targets a tenant with maximum effective cache footprint. It does not guarantee equal footprints, minimum per-tenant reservations, equal cache hit rates, or fairness while cold-first reclamation is active.

The paper's cache allocation/Pareto-efficiency argument assumes fixed-size indivisible blocks and its stated block-feasibility/saturation conditions. The stated properties include:
1. All active demand can be admitted when total active demand fits in cache.
2. Cold blocks whose reclamation admits pending active demand are eventually reclaimed.
3. After cold blocks are reclaimed and the cache is block-saturated, no feasible allocation can weakly increase every tenant's effective footprint and strictly increase at least one.

The cold-first utility argument (Lemma 4) assumes each candidate block has the same positive modeled benefit on a cache hit. Do not generalize this lemma to arbitrary heterogeneous per-block benefits without additional analysis.

A shared physical block is evicted once. Its current physical size is subtracted fractionally from every beneficiary exactly once. Recompute effective footprints after each eviction.

### 15.4 Shared coldness decision: preserve the paper ambiguity

The paper explicitly defines shared-block aggregate value as the sum of beneficiary probabilities, but does not unambiguously specify whether the shared-block cold predicate compares that sum to delta or requires each beneficiary's individual probability to be below delta.

The project has explicitly approved the latter:

$$
ISCOLD(p)\iff \forall u\in U_p:\ P_u(t_{idle}(p))<\delta
$$

Victim ranking remains based on aggregate shared-block value:

$$
VALUE(p)=\sum_{u\in U_p}P_u(t_{idle}(p))
$$

This is a deliberate project resolution of an underspecified paper rule. It is not to be described as an explicit paper equation. Delta remains an individual probability threshold in (0,1).

### 15.5 Fractional arithmetic and physical versus logical units

The paper's equations assume exact fractional shares. Implementation MUST avoid independent rounding that creates or loses cache bytes or attribution cost. Choose and document a conservation-preserving numeric representation (e.g. integer base units plus deterministic residual assignment, rational values, or canonical totals with derived shares).

Keep three units separate:
- **Physical cache footprint:** full allocated fixed-size block bytes. A partially filled final chunk still consumes one full physical block when the backend allocates a full slot.
- **Logical token span:** valid tokens represented by the block.
- **Attribution cost basis:** actual original prefill work represented by that chunk; do not charge padded/nonexistent tokens in a partial final chunk.

Tests must verify conservation in the chosen canonical units.

### 15.6 Reuse observation and model protocol

The paper records inter-access gaps for prefix blocks and fits per-workload-class survival models. It does not fully define whether an access means lookup, completed transfer, or model consumption, nor the aggregation/censoring/bootstrap protocol.

The project has chosen a successful model-level use event as the observation boundary. Every logical block demand counts as an observation, whether it was a hit or miss. Completed intervals feed the baseline reciprocal-mean exponential estimator; censoring-aware MLE remains a separately named extension. Model versions remain immutable for each experiment. All elapsed-time calculations use a monotonic clock.

For each beneficiary, preserve its own workload class, model version, and last-successful-use timestamp. Shared VALUE sums independent beneficiary probabilities. Never attach one lambda to the physical block and apply it to every beneficiary.

### 15.7 CPI profiling protocol

Profile alpha, beta, and gamma independently on the selected model, precision, hardware, serving stack, and cache-transfer path:
- Prefill: marginal GPU time per newly computed prompt token.
- Decode: marginal GPU time per generated token under representative active-batch conditions.
- KV transfer: marginal transfer time per reused token, or equivalent bytes/token divided by measured sustained effective bandwidth.

Use warm-up, repeated controlled measurements, robust per-token estimates, raw sample retention, and uncertainty reporting. Validate the estimates against real serving-step telemetry and representative prompt/cache-hit patterns. Freeze the coefficients for each run. Uniform rescaling of all coefficients preserves CPI ordering; relative coefficient ratios affect scheduling decisions. The paper's Mistral-7B/A10 ratio (approximately 1:10.71:0.07) is a paper reference point, not a default.

### 15.8 Paper evaluation reference matrix

The following are paper reference scenarios, not mandatory hardware settings or claims that the local project can exactly reproduce them. Store each as an experiment profile with source/provenance and label any missing parameters as project-defined.

| Paper evaluation | Reference setup / reported facts | Project reproduction note |
|---|---|---|
| Main serving testbed | Four NVIDIA A10 GPUs (24 GB each), Mistral-7B-Instruct-v0.2; cache capacities 40–120 GB | Local single-GPU serving is a different validation tier |
| Baselines | dynaCC (vLLM/LMCache infrastructure, LRU + FCFS) and VTC-CC (virtual-token fairness, extended with dynaCC cache) | Implement baseline semantics separately and document deviations |
| Cache-only non-backlogged | Five tenants, 120 GB cache, tiered demands and varying request rates | Preserve the non-backlogged condition and report all demand/rate settings |
| Heterogeneous locality | 100 tenants; aggregate demand 230 GB against 120 GB cache in a weak-temporal-locality case | Simulator scale scenario |
| Delta trade-off | Three tenants, 40 GB demand each, 60 GB total cache; compare delta values 0.02/0.05/0.10 and LRU using Gini | Sweep threshold and report both fairness and utilization |
| Shared-prefix fairness | Three tenants, common system prompt about 5,000 tokens; compare VTC-CC and FairCache | Exact prompt, request rates, generation lengths, and repetitions are not fully specified |
| Reuse-model validation | More than 34 million Qwen-Bailian KV access records; four classes (To-B, Thinking, Coder, To-C Chat); Exponential, Weibull, Log-Normal; delta=0.05 | Trace and complete label/split protocol unavailable; do not claim exact reproduction |
| Runtime overhead | 256-token KV blocks; tenant selection about 5 μs at N=100; tenant-state update about 85 μs at N=100; hit update about 28 μs at N=50/C=500 GB; miss eviction up to about 95 μs | Rebenchmark on local hardware; paper microbenchmark details are incomplete |
| Cross-platform/ablation | Qwen2.5-13B on one NVIDIA H20, 200 GB cache; alpha:beta:gamma about 1:7.50:0.054; compare full FairCache with CPI+LRU | Separate paper setup, not the primary A10 experiment |

The paper's trace contains four workload classes and reports mean cold-classification accuracy of 91.9% for Exponential and Weibull, and 88.8% for Log-Normal at delta=0.05. Per-class results and missing trace-label details are recorded in the experiment specification. Accuracy must not be compared without stating the prediction horizon, censoring, split, and shared-block label semantics.

### 15.9 Reference prototype facts that affect implementation choices

The inspected reference is a tightly coupled monorepo with modified vLLM 0.6.2, LMCache, and lmcache-vllm trees; its README describes Python >=3.10 and CUDA-enabled PyTorch, while LMCache build metadata pins Torch 2.4.0. It is not a general-purpose adapter for arbitrary current vLLM versions.

The reference:
- Uses exact contiguous chunk-prefix hashing and key namespaces including model/KV format/parallel worker identity; separate TP ranks have separate cache key namespaces.
- Uses fixed-size local pool chunks; partial final logical chunks may reserve a full physical slot.
- Has fixed API/chat lambda constants rather than empirical per-class fitters, infers request type from request-ID prefixes, stores one lambda per block, and uses wall-clock timestamps.
- Does not expose the inspected FairCache lambda/delta settings through the general LMCache engine config; the fair evictor threshold is a constructor default.
- Separates retrieval, attribution snapshot, and beneficiary update into lock scopes, creating an interleaving risk.
- Has a per-client heap stale-priority validation defect, duplicate beneficiary-footprint decrement on eviction, non-transactional allocation/replacement failure behavior, and a maximum-footprint no-victim fallback that can discard tenant footprint state.
- Uses an instantiated local pool whose allocation exhaustion raises an exception; the backend's None allocation rollback path is not the normal behavior for those pool classes.
- Uses request-ID inference and ambient ContextVars in the adapter path; explicit metadata and safe context propagation are required in this project.

These are audit findings at the inspected source revision, not requirements. The paper and the approved project decisions remain authoritative.

### 15.10 Portability clarification

The framework's architecture target is x86-64, not one CPU/GPU model. The **policy core and simulator** should be OS-portable across supported x86-64 environments wherever the Python/runtime dependencies permit. The **initial physical serving integration and setup script** are Linux-first because the selected inference-engine/KV-cache integration is Linux-oriented. Windows users may use WSL2 for that serving path. Do not claim native serving support on every x86-64 operating system until it is tested. Accelerator backends are optional capabilities; CPU-only simulation must remain independent of them.


## 16. User-configurable model selection and artifact lifecycle

Model choice is a first-class user configuration, not a setup-script source-code edit. The setup/experiment tools consume a dedicated model manifest. Users may select a model appropriate to their available VRAM, RAM, storage, and serving backend.

### 16.1 Model manifest

Add `configs/defaults/model.yaml` and a corresponding strict schema. A selected model profile may override the default manifest. The manifest must describe:
- stable local profile name;
- source type: Hugging Face repository, direct artifact URL, or existing local directory;
- repository/model identifier or URL;
- immutable revision/commit where the source supports it;
- optional expected checksum/manifest and license/acceptance requirements;
- artifact destination relative to the configured artifact root;
- tokenizer identity/revision if separate;
- serving architecture metadata and any required backend capabilities;
- requested precision/quantization and serving load options;
- context length and other model limits;
- download/cache policy and optional authentication reference (never the secret itself).

Do not make the user edit `setup.sh` to change model URLs. A URL is one supported source form, not the only source form. Prefer immutable revisions and verifiable manifests. A mutable branch such as `main` may be used for exploration, but must be resolved to an immutable revision and recorded before an experiment is considered reproducible.

### 16.2 Model source support

The artifact manager must provide a provider interface for:
1. Hugging Face model repositories with pinned revision and standard cache/snapshot behavior.
2. Direct HTTP(S) downloads for supported single-file or manifest-described artifacts, with resume, checksum verification, and safe extraction where applicable.
3. Local directories, which are validated and referenced without copying unless the user requests staging.

Do not assume every model format or URL is loadable by every backend. Validate the manifest, architecture, tokenizer, tensor format, quantization, and serving-engine support before downloading large files where possible, and again after download. Unknown or unsupported formats must fail with actionable diagnostics rather than being guessed.

### 16.3 Artifact layout and ownership

Use a configurable artifact root, defaulting to `artifacts/` under the project workspace, but allow an external path so large weights need not live on the source filesystem. A recommended layout is:

```
artifacts/
  models/
    <model-profile>/
      source-manifest.json
      model-config-and-tokenizer/
      weights/
      download-state/
  profiles/
    cpi/
    hardware/
  traces/
results/
```

The model artifact manager owns model downloads, validation, atomic staging/promotion, and artifact metadata. Experiment results and generated traces are not model artifacts. Never commit model weights, credentials, private tokens, or large downloaded artifacts to Git.

### 16.4 Download safety and reproducibility

- Accept only explicitly configured HTTPS URLs by default. Plain HTTP requires an explicit insecure-download override.
- Never execute downloaded code as part of setup. Model loading with remote custom code is disabled by default and requires explicit user opt-in per model profile.
- Keep authentication tokens in environment variables or an OS credential store; configuration contains only a secret reference/name.
- Check free disk space before download, support resumable transfers, write to a temporary staging directory, verify expected checksums/file manifests, validate the model, then atomically promote to its final artifact path.
- Protect against path traversal and unsafe archive extraction.
- Handle interrupted/failed downloads without presenting partial artifacts as ready.
- Respect repository and model licenses; surface any required user acceptance and do not bypass access controls.
- Reuse an existing artifact only when its resolved source revision and integrity metadata match the requested profile. Otherwise report the mismatch and require explicit update/replace behavior.
- Record source URL/repository, immutable revision, resolved file manifest/checksums, download timestamp, tokenizer revision, and model profile hash. Do not log credentials or signed URL query secrets.

### 16.5 Hardware fit and backend validation

After artifact resolution, detect the actual model architecture and estimate memory needs using model metadata and selected precision/quantization. Validate against currently available device and host memory, reserving configurable headroom for runtime, activations, KV cache, and other processes. Estimates are advisory; perform a controlled load/fit validation before a real experiment. Do not hardcode a minimum GPU model or assume every x86-64 machine has an accelerator.

The model profile must not override detected hardware facts. The user may select a smaller/larger model or precision, but the system must report incompatibility instead of silently changing model, precision, context length, or device.

### 16.6 Model profile versus model artifact versus calibration profile

Keep three separate identities:
- **Model profile:** user's requested model/source/revision, tokenizer, precision/quantization, context/load options.
- **Model artifact:** verified local files actually used.
- **Serving calibration profile:** measured alpha/beta/gamma and relevant performance metadata for one resolved model artifact + tokenizer + precision + serving engine/version + hardware/device + transfer backend configuration.

A change to any calibration-relevant identity invalidates automatic reuse of the old CPI profile. Profiles are immutable and versioned. They must be selected by exact identity match; otherwise require recalibration or an explicitly labelled synthetic/supplied profile. Never silently reuse coefficients from another model or machine.

### 16.7 Simulator independence

The deterministic simulator MUST NOT require model weights, a tokenizer download, an accelerator, or model-serving dependencies. It uses configurable synthetic resource profiles or imported calibration profiles. Real model artifacts are needed only for actual serving/inference and calibration experiments. Model downloads must never be triggered by `--core-only` or simulation-only setup.

### 16.8 Setup and command workflow

Extend setup/CLI with explicit operations such as:
- `setup.sh --core-only`: install core/simulator only; no model download.
- `setup.sh --serving --model-config <path>`: install selected serving extras and resolve/download the selected model.
- `setup.sh --download-model --model-config <path>`: resolve model artifacts without implying that serving dependencies or inference are ready.
- `run_serving.py --model-config <path>`: load the already validated model profile/artifact.
- `validate_model.py --model-config <path>`: validate source, artifact, backend compatibility, and hardware fit.

Exact CLI names may be refined, but operations must remain separate and explicit. Setup must not unexpectedly download multi-gigabyte model weights merely because a user installs the project. No model weights are downloaded without an explicit model-download or serving setup request.

# FairCache — Project Scope

This file defines what the project will build. It is a subset of `IMPLEMENTATION.md`. Anything not listed under **In scope** is out of scope for now.

## In scope

### 1. CPI-aware fair scheduler
- Per-request cost: `CPI = α·(uncached prefill tokens) + β·(decode tokens) + γ·(cache-hit tokens)`.
- One request queue per tenant; always serve the tenant with the lowest cumulative CPI (ties broken by tenant ID).
- A tenant that becomes active again starts at `max(its last CPI, lowest active CPI)`.
- α, β, γ are measured on the serving setup by timing prefill, decode and KV transfer per token, then frozen in config for each run. The simulator uses a labelled synthetic set based on the paper's ratio (about 1 : 10.71 : 0.07).

### 2. Shared-prefix cost attribution
- When a new tenant uses a cached prefix, the prefix's prefill cost is shared among all tenants using it: `P/(k+1)` each.
- Earlier users receive a credit of `P/k − P/(k+1)`; credits reduce future CPI charges, so no tenant's CPI ever goes down.

### 3. Fair cache eviction
- Each tenant's cache footprint counts a shared block as `block size / number of tenants using it`.
- Block value: `P(t) = e^(−λ·t)`, where `t` is the time since last use and `λ` is fitted per workload class as `1 / mean reuse interval`, with a config value as fallback when a class has too little data. A shared block's value is the sum over its tenants.
- When the cache is full:
  1. Evict cold blocks (value below threshold δ), lowest value first.
  2. If no cold block remains, evict the lowest-value block of the tenant with the largest footprint.

### 4. Serving integration
- vLLM 0.6.2 with LMCache, CPU-resident KV cache, single GPU.
- One sequence per request, no chunked prefill, no preemption.
- Tenant ID passed explicitly with each request.
- A block that is being read is never evicted.

### 5. Simulator
- Deterministic, event-driven simulator that runs the same scheduler and cache policy code without a GPU.

### 6. Baselines
- **FCFS + LRU** (dynaCC).
- **VTC-CC**: virtual token counter scheduling with the same cache setup.

### 7. Evaluation
- Scheduler fairness: per-tenant CPI service vs baselines.
- Shared-prefix scenario: 3 tenants with a common long system prompt.
- Cache fairness: per-tenant footprint and hit rate under contention.
- δ trade-off: δ = 0.02, 0.05, 0.10 vs LRU.
- Metrics: per-tenant service, Jain's index, throughput, TTFT, hit rate, cache share.

### 8. Configuration
- Experiment parameters (α, β, γ, λ, δ, cache size, tenants, request rates) live in config files, not in code.

## Out of scope
- Model download and artifact manager.
- Hardware auto-detection in setup (a plain install with pinned dependencies is enough).
- Multi-GPU, chunked prefill, preemption, asynchronous feedback.
- The paper's production-trace experiments.
- Fault-injection and concurrency test suites beyond basic correctness tests.
# FairCache

A modular, configurable research implementation of **FairCache: Demystifying Cache-Induced Unfairness in Multi-Tenant Large Language Model Serving**.

FairCache studies fairness in multi-tenant LLM serving where tenants share a prefix/KV cache. It combines CPI-aware fair scheduling, dynamic shared-prefix cost attribution, and reuse-aware fair cache management.

> **Project status:** Architecture and implementation specifications are committed. Implementation and experimental validation have not yet been completed. No performance or reproduction claims are made.

## Read this first

- [DOCUMENTATION.md](DOCUMENTATION.md) — full system concepts, mathematical model, architecture, configuration, lifecycle semantics, evaluation methodology, portability, and design decisions.
- [IMPLEMENTATION.md](IMPLEMENTATION.md) — normative module contracts, algorithms, state machines, transactions, test gates, setup requirements, and implementation sequence.

These documents are the project's implementation contract. Read DOCUMENTATION first, then IMPLEMENTATION. A reader should be able to understand the design without browsing source files.

## Research paper

Zhuoyan Bai, Bin Gao, Fei Xu, Hanyu Zhao, Zhi Zhou, and Weng-Fai Wong. “FairCache: Demystifying Cache-Induced Unfairness in Multi-Tenant Large Language Model Serving.” *IEEE Transactions on Parallel and Distributed Systems*, 37(11), 2390–2406, 2026. [DOI: 10.1109/TPDS.2026.3729988](https://doi.org/10.1109/TPDS.2026.3729988).

The paper is authoritative for algorithmic definitions, equations, assumptions, and guarantees. The public reference implementation is used only as an implementation reference where it agrees with the paper.

## What the framework does

1. **CPI-aware scheduling** — accounts for GPU prefill, GPU decode, and KV transfer costs in a common virtual service-cost unit.
2. **Shared-prefix attribution** — redistributes the original prefill cost among beneficiaries while preserving monotonic cumulative CPI.
3. **Reuse-aware cache management** — identifies cold blocks using workload-aware reuse models, then applies strict max-footprint fairness eviction.
4. **Deterministic simulation** — evaluates algorithmic correctness and large multi-tenant workloads independently of physical GPU capacity.
5. **Serving integration** — connects the same policy core to a real inference engine and KV-cache backend.

The simulator and serving adapter share the policy core; they must not implement separate versions of the algorithms.

## Architecture and modularity

The framework is split into focused components: configuration, common event/ID types, accounting, attribution, scheduler, reuse models, cache metadata/retrieval/admission/eviction, simulator, serving adapters, workloads, experiments, metrics, and reporting.

Every component has explicit interfaces and state ownership. The policy core must run without vLLM, CUDA, or an NVIDIA GPU. Serving dependencies are optional.

## Configuration-first design

All tweakable parameters belong in external domain-specific configuration files. A supported experiment change must not require editing source code.

Planned configuration domains include:

- `configs/defaults/scheduler.yaml`
- `configs/defaults/cpi.yaml`
- `configs/defaults/attribution.yaml`
- `configs/defaults/cache.yaml`
- `configs/defaults/reuse_models.yaml`
- `configs/defaults/workloads.yaml`
- `configs/defaults/simulator.yaml`
- `configs/defaults/serving.yaml`
- `configs/defaults/experiments.yaml`
- `configs/hardware/` for user-editable hardware/setup profiles.

Resolved configuration snapshots are recorded with experiment results. Runtime state is not configuration. Source code must not hardcode machine-specific CPU/GPU models, device indices, memory capacities, paths, usernames, or accelerator versions.

## Platform and hardware portability

The initial supported platform is x86-64 Linux. Hardware is detected at setup/runtime; GPU acceleration is optional. The CPU-only policy core and simulator should work without accelerator dependencies. User-specific hardware settings belong in setup profiles rather than source code.

The initial physical serving target is a single GPU with CPU-resident KV cache. Exact model, quantization, dependency versions, and cache capacity are selected only after capability and memory-fit measurements. Large tenant counts and cache capacities are evaluated in simulation.

## Setup and installation

The setup script is part of the planned deliverable. Once implemented, the intended workflow will be:

```bash
git clone https://github.com/HaZaRdOuSDeVeLoPeR/FairCache.git
cd FairCache

# Inspect available setup options
./scripts/setup.sh --help

# Install the policy core and simulator only
./scripts/setup.sh --core-only

# Or install core plus a compatible serving stack
./scripts/setup.sh --serving --profile configs/hardware/<your-profile>.yaml
```

Replace the profile placeholder with a hardware profile you create or select. The setup script is not yet present; these commands describe the planned interface and must not be treated as runnable today.

The setup process will detect host capabilities, create an isolated environment, select compatible pinned dependencies, validate the installation, and write an environment report. It will not use sudo implicitly or download model weights without an explicit user action.

### Manual setup

Manual dependency installation instructions will be added with the setup script and pinned dependency manifests. Core/simulator dependencies and optional serving/accelerator dependencies will be documented separately. Do not install an arbitrary latest vLLM/PyTorch combination and assume compatibility.

## Initial implementation scope

The accepted initial serving profile is deliberately constrained:

- one sequence per request;
- non-chunked prefill;
- preemption disabled;
- synchronous execution feedback;
- single-GPU physical serving;
- CPU-resident KV cache.

These are initial project scope decisions, not claims that the research paper itself disables these features. Extensions require dedicated correctness tests and documentation.

## Evaluation strategy

The project uses complementary evaluation tiers:

1. Deterministic algorithmic simulation for invariants, concurrency, and paper-scale tenant/cache scenarios.
2. Single-GPU serving integration for real inference, cache transfers, and measured CPI coefficients.
3. Larger-scale simulation/emulation for scenarios that exceed local physical resources.
4. Comparative experiments and ablations against documented scheduler/cache baselines.

Results will report fairness, throughput, latency, cache allocation/hit rates, attribution conservation, reuse-model quality, metadata overhead, and experiment provenance. Single-GPU results will not be extrapolated to multi-GPU performance.

## Repository status and planned layout

The repository currently contains the project specification and research reference. The implementation tree below is the intended modular layout and will be populated in staged implementation work:

```
FairCache/
  README.md
  DOCUMENTATION.md
  IMPLEMENTATION.md
  configs/
    defaults/
    hardware/
  schemas/
  scripts/
  src/faircache/
    config/
    common/
    accounting/
    attribution/
    scheduler/
    reuse/
    cache/
      metadata/
      retrieval/
      admission/
      eviction/
    simulator/
    serving/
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

## Contributing and change control

Before changing implementation behavior, consult both normative documents. Any change that affects an invariant, algorithm, configuration contract, or approved design decision must be proposed and explicitly reviewed. Intentional deviations must include rationale, alternatives, semantic impact, tests, and impact on paper-reproduction claims.


## User-configurable LLM models

The framework is designed to let each user select a model appropriate for their own hardware. Model selection is configured through a model manifest/profile; users do not edit the setup script or source code to change download URLs.

Supported source types are planned to include Hugging Face repositories with pinned revisions, direct HTTPS artifact URLs with integrity checks, and existing local model directories. Model artifacts live under a configurable artifact root (default `artifacts/models/`, which can be placed on a separate disk). Model weights are not committed to Git.

The setup workflow will keep three things separate:
- model profile (requested source, revision, tokenizer, precision and context settings);
- verified local model artifact;
- CPI calibration profile measured for the exact model artifact, serving stack, precision, hardware and KV-transfer path.

Changing a model or calibration-relevant serving/hardware setting requires a matching calibration profile or a new calibration run. The framework must not silently reuse coefficients from a different model or machine.

Simulation and core-only installation do not require or download an LLM. Model downloads are explicit opt-in operations. Downloads must support integrity verification, safe staging, resumability where available, license/access requirements, and credential redaction. Remote model code is disabled by default. See the model configuration and artifact lifecycle requirements in DOCUMENTATION.md and IMPLEMENTATION.md.


## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).

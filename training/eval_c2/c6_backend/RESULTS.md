# Checkpoint C6 — ARM64 CPU Thread/Batching Sweep & Unprivileged Hexagon FastRPC Lab

## 1. Shared-Prefix Multi-Branch Batching vs Unbatched Candidate Scoring (`monolith-v2-hq8.linfer`)

| Mode | Groups | Scoring `p50` (ms) | Scoring `p95` (ms) | CPU Time / Group (ms) | Max Abs Score Diff |
|---|---:|---:|---:|---:|---:|
| Unbatched isolated candidates | `52` | `127.62` | `198.02` | `140.73` | `0.000000` |
| **Batched Shared-Prefix Branch Trie** | **`52`** | **`7.12`** | **`13.22` (`14.97x` faster)** | **`78.27`** | **`0.000000`** |

## 2. ARM64 CPU Thread-Count Sweep (`N = 200` Stratified `sealed_acceptance` Cases)

| ARM64 Threads | Warm Commit `p50 / p95 / p99` (ms) | Cold Prefill `p50 / p95` (ms) | Total CPU Time / Case (ms) | Max Logit Diff vs `1T` | Decision Parity vs `1T` |
|---:|---|---|---:|---:|---:|
| `1` | `4.96 / 10.61 / 13.21` | `9.56 / 11.51` | `14.84` | `0.000000` | `200 / 200` (`100.0%`) |
| `2` | `5.84 / 25.63 / 37.29` | `10.31 / 33.93` | `21.93` | `0.000000` | `200 / 200` (`100.0%`) |
| `4` | `20.38 / 43.91 / 53.54` | `34.81 / 52.80` | `52.62` | `0.000000` | `200 / 200` (`100.0%`) |

## 3. Unprivileged Hexagon FastRPC NDK Probe & Fallback Decision

- **In-process NDK probe (`engine/src/hexagon_probe.{h,cpp}`, `NativeEngine.probeHexagonLab`)**: probes `dlopen("libcdsprpc.so")`, `remote_session_control(FASTRPC_UNSIGNED_MODULE, CDSP)`, and `remote_handle64_open` strictly under the unprivileged process UID with zero root, daemon, or SideSystem dependencies.
- **Forced-fault & lifecycle resilience**: verified immediate `< 0.1 ms` fail-closed fallback to `lean-infer-arm64-cpu` across `dlopen_unavailable`, `dlsym_incomplete`, `unsigned_pd_rejected`, and `skel_open_blocked`, plus `ScoreOutcome::Cancelled` on cancellation and lexicon-only fallback on missing/corrupt `.linfer` artifacts.
- **Production Backend Decision**: **Retain `lean-infer` ARM64 CPU (`1` thread, ARMv8.2+ `SDOT` + Shared-Prefix Branch Trie)**. Single-thread ARM64 `SDOT` + Branch Trie already achieves `p50 = 4.96 ms, p95 = 10.61 ms <= 22.0 ms` with the lowest total CPU energy per commit (`14.84 ms`, zero thread-synchronization wakeup overhead), and unprivileged third-party Android app UIDs lack OEM-signed CDSP Skel access without a `>= 20%` verified end-to-end win.

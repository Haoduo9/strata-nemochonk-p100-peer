# Benchmarks and raw timings

All runs used the same model and prompt text. Sampling: `temperature=0`,
`reasoning_effort=none`. The reported `timings` are the engine's own JSON
fields from `/v1/chat/completions`.

## Peer-pool build (40HX primary + P100 peer)

Engine: official Strata `0.1.96` (`3cc82e5`), built with
`-DSTRATA_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES="60;75"`,
profile `gpu: [1, 0]`, args `--peer-device 1 --peer-pool --ctx 8192`.
Load: 633.5 s.

| Request | prompt_n | prompt_ms | prefill | predicted_n | predicted_ms | decode | expert cache hit |
|---|---:|---:|---:|---:|---:|---:|---:|
| short question | 18 | 636.0 | 28.3 tok/s | 8 | 208.5 | 38.4 tok/s | 35.6 % |
| 609-token passage summary | 609 | 1729.1 | 352.2 tok/s | 24 | 559.6 | 42.9 tok/s | 39.0 % |
| short prompt, 85-token answer | 27 | 277.4 | 97.3 tok/s | 85 | 1695.1 | 50.1 tok/s | 72.0 % |

Raw `timings` (609-token request):

```json
{"cache_n": 0, "prompt_n": 609, "prompt_ms": 1729.1, "prompt_per_token_ms": 2.839,
 "prompt_per_second": 352.2, "predicted_n": 24, "predicted_ms": 559.6,
 "predicted_per_token_ms": 23.317, "predicted_per_second": 42.9,
 "draft_n": 0, "draft_n_accepted": 0}
```

GPU/power during that request: P100 max 33 °C / 116 W / 66 % util,
40HX max 46 °C / 105 W / 71 %. CPU package 39 °C, ~2.3 GHz (schedutil).
Engine load layout:

```
[ncx] experts: PEER-POOL (host-staged),
      GPU1 10.96 GiB (5668 experts) +
      GPU0 POOL 3.30 GiB (1667 hot + 128 scratch, elastic VMM) +
      pinned RAM 16.90 GiB + pageable RAM 0.00 GiB
[ncx] READY: ... load 633.5s
[ncx] serve: speculative decode off (experts in VRAM 51%, expected hit mass 87%)
```

Full logs: [`logs/peer-engine.log`](../logs/peer-engine.log),
[`logs/peer-serve.log`](../logs/peer-serve.log).

## Official 0.1.96 binary, 40HX only

The same model on the same 40HX with the official shipped CUDA 12 package
(`strata-nemochonk 0.1.96`, `archs sm_61..sm_120`), no peer. Load: 943.9 s.

| Request | prompt_n | prompt_ms | prefill | predicted_n | predicted_ms | decode | expert cache hit |
|---|---:|---:|---:|---:|---:|---:|---:|
| short question | 18 | 1543.3 | 11.7 tok/s | 8 | 442.3 | 18.1 tok/s | — |
| 609-token passage summary | 609 | 3170.1 | 192.1 tok/s | 24 | 1118.9 | 21.5 tok/s | 31.6 % |

Layout: 40HX 7.28 / 7.60 GiB used; POOL 1611 hot + 128 scratch (3.32 GiB);
pinned RAM 27.86 GiB.

Logs: [`logs/single-40hx-engine.log`](../logs/single-40hx-engine.log),
[`logs/single-40hx-serve.log`](../logs/single-40hx-serve.log).

## Earlier approaches (for comparison only)

- **Old P100 fork 0.1.84 (`zzzprojectpage/P100-Strata-Special-Kernels`
  lineage), 40HX primary + P100 peer, static peer slots** (no `--peer-pool`):
  609-token prompt prefill **31.7 tok/s**, decode **12.2 tok/s**, expert cache
  hit 77.9 %; load 599 s; 54.3 % of experts in VRAM (72 slots/MoE on the
  40HX, 206 slots/MoE on the P100). This old fork lacks the current
  Turing/int8-dp4a expert paths, hence the slow result.
- **Old P100 fork 0.1.84, P100 only**: 336-token prompt prefill **9.31 tok/s**,
  decode **4.27 tok/s**, expert cache hit 51.6 %; P100 11853 MiB, 29-30 °C,
  max 66 W.
- **Official shipped CUDA 12 package on P100 alone**: loads the model and
  passes `gbench`, but inference fails after block 0 with
  `CUDA error after block 0 (lid 0): no kernel image is available for
  execution on the device` (the package has no `sm_60` archs). That is why
  this repository builds from source.

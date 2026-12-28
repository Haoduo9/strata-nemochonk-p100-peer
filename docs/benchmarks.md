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

## Tuning: `NCX_TMAX=1024` / `--tmax 1024` (+ `--kv q4_0`)

Same peer-pool build, `--ctx 8192`, with `--kv q4_0 --tmax 1024` and
`NCX_TMAX=1024`. The equal 609-token prompt (first request after load):

| | default Tmax 512 | Tmax 1024 |
|---|---:|---:|
| prefill | 352.2 tok/s | **434.4 tok/s** |
| decode | 42.9 tok/s | 44.8 tok/s |
| prompt_ms | 3170.1 (earlier official run) | 1402.1 |
| load | 633.5 s | 747.3 s |
| expert slots | P100 5668 + 40HX 1667 | P100 5556 + 40HX 1495 |
| experts in VRAM / hit mass | 51 % / 87 % | 49 % / 86 % |
| scratch | 0.45 GiB | 0.70 GiB |

For the Tmax-1024 run the short 18-token request after load showed
prefill 15.8 tok/s / decode 38.0 tok/s (first request); the 27-token prompt
showed prefill 99.5 tok/s and an 85-token answer at 49.3 tok/s.

Raw timings for the 609-token request:

```json
{"cache_n": 0, "prompt_n": 609, "prompt_ms": 1402.1,
 "prompt_per_token_ms": 2.302, "prompt_per_second": 434.4,
 "predicted_n": 24, "predicted_ms": 536.0,
 "predicted_per_token_ms": 22.333, "predicted_per_second": 44.8,
 "draft_n": 0, "draft_n_accepted": 0}
```

Load layout:

```
[ncx] PLAN: context 0.78 + trunk 2.46 + state 0.04 (kv_max 0.03 elastic)
      + scratch 0.70 + experts 3.25 (pool 1365) = 7.23 GiB of budget 7.60 GiB
[ncx] experts: PEER-POOL (host-staged), GPU1 10.74 GiB (5556 experts)
      + GPU0 POOL 2.96 GiB (1495 hot + 128 scratch, elastic VMM)
      + pinned RAM 17.11 GiB + pageable RAM 0.00 GiB
[ncx] READY: ... load 747.3s
```

Logs: [`logs/peer-tuned-engine.log`](../logs/peer-tuned-engine.log),
[`logs/peer-tuned-serve.log`](../logs/peer-tuned-serve.log).

## 8K prompt and 384K context

### 8K prompt (Tmax 1024 config, `--ctx 8192`)

`prompt_n` 8045 (68 repeats of the test paragraph plus an instruction),
`max_tokens` 16:

```json
{"prompt_n": 8045, "prompt_ms": 16492.9, "prompt_per_token_ms": 2.05,
 "prompt_per_second": 487.8, "predicted_n": 16, "predicted_ms": 357.4,
 "predicted_per_second": 44.8, "draft_n": 0, "draft_n_accepted": 0}
```

GPU power/temperatures during the request: P100 max 36 °C / 130.9 W / 92 %,
40HX max 55 °C / 132.8 W / 100 %, CPU package 42 °C, ~3.0 GHz.

### `--ctx 384000 --kv q4_0` (same peer-pool pair)

Load 782.2 s; startup lines:

```
[ncx] elastic KV ON (granule 2.0 MiB, ctx=384000, kv=q4_0 from --kv)
[ncx] PLAN: context 0.78 + trunk 2.46 + state 0.04 (kv_max 1.58 elastic)
      + scratch 0.72 + experts 3.23 (pool 1355) = 7.23 GiB of budget 7.60 GiB
[ncx] experts: PEER-POOL (host-staged), GPU1 10.74 GiB (5556 experts)
      + GPU0 POOL 2.94 GiB (1481 hot + 128 scratch, elastic VMM)
      + pinned RAM 17.11 GiB + pageable RAM 0.00 GiB
[ncx] READY: ... load 782.2s
[ncx] serve: speculative decode off (experts in VRAM 49%, expected hit mass 86%)
```

`/v1/models` reported `max_model_len` / `context_length` 384000. After the
reload, an 18-token request returned normally (prefill 15.1 tok/s, decode
35.7 tok/s), and the 8045-token prompt ran at **480.5 tok/s** prefill
(16.74 s) with 16 tokens at 40.2 tok/s. At 8K the KV mapped 0.047 GiB of the
1.58 GiB reserved. **No full 384K prompt** was run.

Logs: [`logs/peer-384k-engine.log`](../logs/peer-384k-engine.log),
[`logs/peer-384k-serve.log`](../logs/peer-384k-serve.log).

## Environment / option notes

- `STRATA_HC_TC_SM75`: not present anywhere in the Strata repository.
- `STRATA_PF_FUSED`, `STRATA_PREFILL_RING`: main-engine prefill settings
  (`engine/src/prefill/`); ncx does not include or read that code.
- `--elastic`, `--prefill`: not ncx options. ncx's argument parser ignores
  unknown `--flags` (and their values) silently, so they are no-ops.
  Elastic KV is already auto-enabled on cards <= 24.5 GiB; prefill chunk is
  set with `--tmax` / `NCX_TMAX`.
- MTP: `drafting: off`, no `--dmtp5` file; the Turing arch table rates DMTP-5
  at x0.68 and defaults it off.
- mmproj/vision: not loaded.
- `--kv q4_0` is valid and was used for the 384K config; quality effects at
  long context were not evaluated.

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

# NemoChonk on Tesla P100 + CMP 40HX (`--peer-pool`, official Strata 0.1.96)

Build recipe, `strata serve` profile and measurements for running
**NemoChonk-Nano-95B-A7B** on a mixed pair of old NVIDIA cards:

- **CMP 40HX (sm_75, 8 GB) — primary**: dense layers, KV, its own expert pool
- **Tesla P100-PCIE-12GB (sm_60) — peer expert tier**

using the **official Strata source** (v0.2.44 / engine **0.1.96**, commit
`3cc82e5`) built with `STRATA_EXPERIMENTAL_SM60=ON` and
`CMAKE_CUDA_ARCHITECTURES="60;75"`, with `--peer-device 1 --peer-pool`.
**No source patches are needed.**

This is a source build because the shipped CUDA 12 NemoChonk package still
declares `sm_61, sm_70, sm_75, ...` (no `sm_60`), and on this machine the
package on a P100 alone stops with `no kernel image is available` after
block 0.

## Results

Same GGUF (`NemoChonk-Nano-95B-A7B-Preview-Uncensored-GSQ-RCO-IQ2_S.gguf`,
34,279,095,904 B), same prompts, `temperature=0`, `reasoning_effort=none`:

| Setup | Prompt | prefill | decode |
|---|---:|---:|---:|
| Official 0.1.96 CUDA12 binary, 40HX only | 609 tok | 192.1 tok/s | 21.5 tok/s |
| **this build, 40HX primary + P100 peer-pool** | 609 tok | **352.2 tok/s** | **42.9 tok/s** |
| this build + `NCX_TMAX=1024` / `--tmax 1024` (+ `--kv q4_0`) | 609 tok | **434.4 tok/s** (+23 %) | 44.8 tok/s |
| same, 8K context prompt | 8045 tok | **487.8 tok/s** | 44.8 tok/s (16-token answer) |
| 384K-context config, 8K prompt after reload | 8045 tok | 480.5 tok/s | 40.2 tok/s (16-token answer) |
| this build | 27 tok | 97.3 tok/s | **50.1 tok/s** (85-token answer) |
| earlier sm_60 fork 0.1.84, 40HX + P100 peer | 609 tok | 31.7 tok/s | 12.2 tok/s |
| earlier sm_60 fork 0.1.84, P100 only | 336 tok | 9.3 tok/s | 4.3 tok/s |

Load: **633.5 s** (head-to-head official single-40HX run: 944 s).
During the 609-token test: P100 max 33 °C / 116 W / 66 %, 40HX max 46 °C /
105 W / 71 %. P100 12 GB peer held **5668 experts (10.96 GiB)**, the 40HX
pool **1667 hot + 128 scratch (3.30 GiB)**, pinned host RAM 16.90 GiB.
Engine log: `experts in VRAM 51%, expected hit mass 87%`.

Speculative decode was auto-disabled by the peer-pool gate (local covered
hit < 0.40, see `serve: speculative decode off ...`); forcing `--spec 1`
was not tried.

Details and the raw timings are in [docs/benchmarks.md](docs/benchmarks.md);
logs are in [logs/](logs/).

## Hardware / software

- GPU 0: Tesla P100-PCIE-12GB (`sm_60`), driver `580.196.11`
- GPU 1: CMP 40HX (`sm_75`, shows as `NVIDIA GeForce RTX 2070`, 36 SMs, 8 GB)
- Xeon E5-2698 v3, 46 GB RAM, Linux 6.14, CUDA 12.6, gcc 13.3

(Two 12 GB + 8 GB cards are physically connected through the PCIe host
bridge, `nvidia-smi topo -m` = `PHB`.)

## Build

Needs Linux x86-64, CUDA **12.x** (CUDA 13 dropped Pascal/sm_60), CMake and
git. The build is about 4 minutes on 12 cores.

```bash
bash scripts/build.sh
# → build-sm60-sm75/nemochonk/ncx
```

or manually:

```bash
git clone --filter=blob:none --no-checkout --depth 200 https://github.com/Niko1221/Strata.git Strata
cd Strata && git sparse-checkout init --cone && git sparse-checkout set engine
git checkout 3cc82e5

cmake -S engine -B build-sm60-sm75 \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_NEMOCHONK=ON \
  -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DCMAKE_CUDA_ARCHITECTURES="60;75" \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DSTRATA_BUILD_TESTS=OFF

cmake --build build-sm60-sm75 --target ncx -j 12
```

**Use the `ncx` target**, not `strata-nemochonk`:

- `build-sm60-sm75/nemochonk/ncx` (103 MB) is the runtime the Terminal's
  `--serve` line protocol expects; `--version` prints
  `strata-nemochonk 0.1.96 (ncx runtime, NemoChonk .strata v3.1, CUDA)`.
- `build-sm60-sm75/nemochonk/strata-nemochonk` (built from `nc_main.cpp`) is
  a different entry point and rejects `--peer-pool` with
  `Unknown argument: --peer-pool`. The installed `strata-nemochonk` package
  binary is the ncx runtime.

## Prebuilt binary

A prebuilt build of this `ncx` (`sm_60;sm_75`, CUDA 12.6) is attached to the
[releases](https://github.com/Haoduo9/strata-nemochonk-p100-peer/releases).
It is an **unmodified build of Strata 0.1.96** (MIT, commit `3cc82e5`); see the
release's `NOTICE.md` and `LICENSE.strata`. CUDA 12.x runtime libraries are
not bundled, and no model weights are included.

## Run

The easiest way is to let Strata create a model config once (or reuse an
existing one for this model), then adapt it with `scripts/make-profile.sh`:

```bash
# adapt an existing Strata NemoChonk run config for this model
BASE=profiles/nemochonk-0196-peer.example.json \
EXE=$PWD/build-sm60-sm75/nemochonk/ncx \
MODEL=/data/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GSQ-RCO-IQ2_S.gguf \
OUT=profiles/nemochonk-384k.local.json \
CTX=384000 KV=q4_0 TMAX=1024 \
bash scripts/make-profile.sh

strata serve --profile profiles/nemochonk-384k.local.json
```

The important fields of the resulting profile (see
[profiles/nemochonk-0196-384k.example.json](profiles/nemochonk-0196-384k.example.json)):

```json
{
  "exe": "/path/build-sm60-sm75/nemochonk/ncx",
  "gpu": [1, 0],
  "args": ["--model", "/path/model.gguf", "--ctx", "384000",
           "--peer-device", "1", "--peer-pool",
           "--kv", "q4_0", "--tmax", "1024"],
  "env": {"NCX_TMAX": "1024"}
}
```

`"gpu": [1, 0]` makes the Terminal set
`CUDA_DEVICE_ORDER=PCI_BUS_ID` + `CUDA_VISIBLE_DEVICES=1,0`, so CUDA0 is
the 40HX (primary) and CUDA1 the P100 (peer). The Terminal appends
`--ram-gib N` itself. From the Terminal log:

```
[strata] cards in stage order: GPU 1, then GPU 0 (as nvidia-smi numbers them); ...
[strata] GPUs [1, 0]: the later card(s) serve as the peer expert tier (--peer-device)
```

Server: `http://127.0.0.1:8080/v1` (OpenAI) and `/v1/messages` (Anthropic);
model id from the profile (`nemochonk-custom-nemochonk-uncensored-iq2-s` in
the example).

## What the engine log shows

```
[ncx] ARCH NVIDIA GeForce RTX 2070: sm_75, 36 SMs, L2 4 MiB, VRAM 7.6 GiB
      -> class Turing, ... experts int8 dp4a, 16-bit activations
[ncx] experts: PEER-POOL (host-staged),
      GPU1 10.96 GiB (5668 experts) +
      GPU0 POOL 3.30 GiB (1667 hot + 128 scratch, elastic VMM) +
      pinned RAM 16.90 GiB + pageable RAM 0.00 GiB
[ncx] READY: ... load 633.5s
[ncx] serve: speculative decode off (experts in VRAM 51%, expected hit mass 87%)
```

With `--peer-pool` the engine labels the primary's own pool `GPU0` and the
peer `GPU1` regardless of the `CUDA_VISIBLE_DEVICES` order; here the peer
(P100) is the 10.96 GiB tier.

## Tuning and context

### Tmax (`NCX_TMAX=1024` / `--tmax 1024`)

For a primary card under 10 GiB, ncx clamps the prefill Tmax to **512**
unless `NCX_TMAX` or `--tmax` is set (Turing's table value is 1024,
"prefill +26 %"). On the 40HX (7.6 GiB):

| 609-token prompt | Tmax 512 (default) | Tmax 1024 (+ `--kv q4_0`) |
|---|---:|---:|
| prefill | 352.2 tok/s | **434.4 tok/s (+23 %)** |
| decode | 42.9 tok/s | 44.8 tok/s |
| load | 633.5 s | 747.3 s |
| experts in VRAM | 51 % (5668 + 1667) | 49 % (5556 + 1495) |
| expected hit mass | 87 % | 86 % |

The larger chunk costs scratch VRAM (0.45 → 0.70 GiB), which shrinks both
expert pools and slows the load. The `--kv q4_0` part only changes KV from
0.08 to 0.03 GiB at 8K; the prefill gain is the Tmax change.

### 8K prompt and 384K context

- **8K context prompt**: an 8045-token prompt ran at **487.8 tok/s** prefill
  (2.05 ms/token, 16.49 s), then 16 tokens at 44.8 tok/s. P100 max 36 °C /
  131 W / 92 %, 40HX max 55 °C / 133 W / 100 %, CPU 42 °C ~3.0 GHz.
- **`--ctx 384000 --kv q4_0`**: load 782.2 s. KV is elastic, max **1.58 GiB**;
  0.047 GiB was mapped for the 8K test. Layout: P100 5556 experts
  (10.74 GiB), 40HX pool 1481 hot + 128 scratch (2.94 GiB), pinned host RAM
  17.11 GiB; 49 % of experts in VRAM, expected hit mass 86 %; spec decode
  off. After reload the 8K prompt prefilled at 480.5 tok/s and decoded 16
  tokens at 40.2 tok/s. A full 384K prompt was **not** tested.

### What is off

- **MTP (DMTP-5)** is not loaded: no `--dmtp5`/drafter file and `drafting: off`;
  the Turing table rates DMTP-5 at x0.68, so the default is off.
- **mmproj / vision** is not attached (`--mmproj` absent; text-only model set).
- Speculative decode is auto-off under peer-pool (local covered hit < 40 %).
- The generic `STRATA_PF_FUSED` / `STRATA_PREFILL_RING` prefill variables are
  for the main Strata engine; ncx has its own prefill and does not read them
  (`STRATA_HC_TC_SM75` does not exist anywhere in the repo). `--elastic` and
  `--prefill` are not ncx options; its parser silently ignores unknown
  arguments. Use `--tmax`/`NCX_TMAX`, `--kv`, `--peer-*` instead.

## Notes

- `--peer-pool` is accepted but not listed in `--help` (gated on
  `!STRATA_USE_HIP` in `ncx_main.cu`).
- The P100 is **not a read-only cache**: it holds expert slots and computes
  its experts. There is no "storage-only" mode in ncx.
- `--peer-pool` is what makes a 12 GB + 8 GB pair work when all 27.86 GiB of
  experts do not fit: remaining experts stay in pinned host RAM.
- Old fork results (0.1.84, static peer slots) are included only for
  comparison; those builds used the P100 kernel port in
  [Haoduo9/strata-p100-v40](https://github.com/Haoduo9/strata-p100-v40).
- Related upstream discussion:
  [issue #10354, comment with these measurements](https://github.com/Niko1221/Strata/issues/10354#issuecomment-8125552595),
  [#10583](https://github.com/Niko1221/Strata/issues/10583),
  [#10523](https://github.com/Niko1221/Strata/issues/10523),
  [#10716](https://github.com/Niko1221/Strata/issues/10716),
  [#11799](https://github.com/Niko1221/Strata/pull/11799).
- Model weights, tokenizer files and binaries are not included.

## License

Scripts and docs here are MIT (see [LICENSE](LICENSE)); Strata itself is MIT,
Copyright (c) 2026 Niko1221 and the Strata contributors.

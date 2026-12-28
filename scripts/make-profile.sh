#!/usr/bin/env bash
# Adapt an existing Strata NemoChonk run config into a peer-pool profile.
#
# BASE is a run config created by Strata for this model, for example
# ~/.local/share/strata/install/strata-nemochonk-custom-<name>.json, or one of
# the profiles/*.example.json files in this repository.
#
#   BASE=profiles/nemochonk-0196-peer.example.json \
#   EXE=$PWD/build-sm60-sm75/nemochonk/ncx \
#   MODEL=/data/models/model.gguf \
#   OUT=profiles/nemochonk-384k.local.json \
#   CTX=384000 KV=q4_0 TMAX=1024 \
#   bash scripts/make-profile.sh
#
# "gpu": [1, 0] means the GPU that nvidia-smi numbers 1 (here: CMP 40HX) is the
# primary (CUDA0) and GPU 0 (Tesla P100) is the peer expert tier (CUDA1).
#
# TMAX (optional) sets --tmax and NCX_TMAX. Relevant on a primary card under
# 10 GiB: ncx otherwise clamps the prefill Tmax to 512 (Turing's table value
# is 1024). KV (optional) is the KV type: bf16, q8_0 or q4_0.
set -euo pipefail

: "${BASE:?set BASE to a Strata run config for the NemoChonk model}"
: "${EXE:?set EXE to build-sm60-sm75/nemochonk/ncx}"
OUT="${OUT:-$PWD/profiles/nemochonk-peer.local.json}"
PORT="${PORT:-8080}"
CTX="${CTX:-8192}"
KV="${KV:-}"
TMAX="${TMAX:-}"

python3 - "$BASE" "$EXE" "$OUT" "$PORT" "$CTX" "$KV" "$TMAX" "${MODEL:-}" <<'PY'
import json
import pathlib
import sys

base, exe, out, port, ctx, kv, tmax, model = sys.argv[1:9]
cfg = json.loads(pathlib.Path(base).read_text())
cfg["exe"] = str(pathlib.Path(exe).resolve())
cfg["lib_dirs"] = []
cfg["gpu"] = [1, 0]           # primary 40HX, peer P100 (nvidia-smi numbering)
cfg["port"] = int(port)
cfg["drafting"] = "off"

args = [str(a) for a in (cfg.get("args") or [])]

def set_arg(args, flag, value):
    if flag in args:
        i = args.index(flag)
        if i + 1 < len(args):
            args[i + 1] = str(value)
        else:
            args.append(str(value))
    else:
        args += [flag, str(value)]

def drop_arg(args, flag):
    while flag in args:
        i = args.index(flag)
        end = i + (2 if i + 1 < len(args) and not args[i + 1].startswith("--") else 1)
        del args[i:end]

if model:
    set_arg(args, "--model", str(pathlib.Path(model).resolve()))
set_arg(args, "--ctx", ctx)
for flag in ("--peer-device", "--peer-pool", "--kv", "--tmax", "--elastic", "--prefill"):
    drop_arg(args, flag)
args += ["--peer-device", "1", "--peer-pool"]
if kv:
    args += ["--kv", kv]
if tmax:
    args += ["--tmax", tmax]

cfg["args"] = args
env = dict(cfg.get("env") or {})
# The STRATA_* prefill variables belong to the main engine, not ncx.
for dead in ("STRATA_HC_TC_SM75", "STRATA_PF_FUSED", "STRATA_PREFILL_RING"):
    env.pop(dead, None)
if tmax:
    env["NCX_TMAX"] = str(tmax)
    cfg["env"] = env
elif "env" in cfg:
    cfg["env"] = env

if "log" in cfg:
    cfg["log"] = str(pathlib.Path(out).with_suffix(".engine.log").resolve())

pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
pathlib.Path(out).write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n")
print(f"wrote {out}")
print("args:", " ".join(args))
print("env:", env)
PY

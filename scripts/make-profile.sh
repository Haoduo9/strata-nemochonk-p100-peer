#!/usr/bin/env bash
# Adapt an existing Strata NemoChonk run config into a peer-pool profile.
#
# BASE is a run config created by Strata for this model, for example
# ~/.local/share/strata/install/strata-nemochonk-custom-<name>.json, or the
# profiles/nemochonk-0196-peer.example.json in this repository.
#
#   BASE=~/.local/share/strata/install/strata-nemochonk-custom-demo.json \
#   EXE=$PWD/build-sm60-sm75/nemochonk/ncx \
#   OUT=profiles/nemochonk-peer.local.json \
#   ./scripts/make-profile.sh
#
# "gpu": [1, 0] means the GPU that nvidia-smi numbers 1 (here: CMP 40HX) is the
# primary (CUDA0) and GPU 0 (Tesla P100) is the peer expert tier (CUDA1).
set -euo pipefail

: "${BASE:?set BASE to a Strata run config for the NemoChonk model}"
: "${EXE:?set EXE to build-sm60-sm75/nemochonk/ncx}"
OUT="${OUT:-$PWD/profiles/nemochonk-peer.local.json}"
PORT="${PORT:-8080}"
CTX="${CTX:-8192}"

python3 - "$BASE" "$EXE" "$OUT" "$PORT" "$CTX" <<'PY'
import json
import pathlib
import sys

base, exe, out, port, ctx = sys.argv[1:6]
cfg = json.loads(pathlib.Path(base).read_text())
cfg["exe"] = str(pathlib.Path(exe).resolve())
cfg["lib_dirs"] = []
cfg["gpu"] = [1, 0]           # primary 40HX, peer P100 (nvidia-smi numbering)
cfg["port"] = int(port)
cfg["drafting"] = "off"

args = [str(a) for a in (cfg.get("args") or [])]
# Keep the model path, force our context, add the peer flags.
def set_arg(args, flag, value):
    if flag in args:
        i = args.index(flag)
        if i + 1 < len(args):
            args[i + 1] = str(value)
        else:
            args.append(str(value))
    else:
        args += [flag, str(value)]

set_arg(args, "--ctx", ctx)
if "--peer-device" not in args:
    args += ["--peer-device", "1", "--peer-pool"]
cfg["args"] = args
if "log" in cfg:
    cfg["log"] = str(pathlib.Path(out).with_suffix(".engine.log").resolve())

pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
pathlib.Path(out).write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n")
print(f"wrote {out}")
print("args:", " ".join(args))
PY

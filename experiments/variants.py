"""Offline authoring only. No Adaptive product launches this process or loads Python."""

import argparse
import hashlib
import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from coreai import authoring as ai

# Keep the independent oracle and authoring code in experiments. No legacy
# executor, binding or compiled Python extension is loaded.
from oracles import graphs, reference


def write_array(root, file, a):
    dest = root / file
    if dest.exists():
        if dest.read_bytes() != a.tobytes():
            raise ValueError(f"{file} changed")
        return
    with dest.open("xb") as f:
        f.write(a.tobytes())


def generate(root, n, names):
    root.mkdir(exist_ok=True, parents=True)
    if n < 1 or n > 4096 or not names:
        raise ValueError("use a supported length and at least one variant")
    if set(names) - set(graphs.ENCODERS + graphs.DECODERS) or "fixed_native" in names:
        raise ValueError("unsupported variant or unqualified native read-after-write graph")
    dec = any(kind in graphs.DECODERS for kind in names)
    enc = any(kind in graphs.ENCODERS for kind in names)
    if dec:
        for i in range(2):
            x = reference.inputs(n + 16, seed=821 + i)
            # Complete independent full-prefix causal reference, including all
            # 16 distinct future decoder inputs, with a triangular visibility mask.
            y = reference.forward(x, causal=True)
            write_array(root, f"d{i}-x.f16", x)
            write_array(root, f"d{i}-y.f32", y)
            write_array(root, f"d{i}-kv.f32", reference.projected_cache(x))
    if enc:
        for length in [n, n + 1] if set(names) & {"dynamic", "multi"} else [n]:
            x = reference.inputs(length, seed=291)
            write_array(root, f"e{length}-x.f16", x)
            write_array(root, f"e{length}-y.f32", reference.forward(x))
    for kind in names:
        dest = root / (kind + ".aimodel")
        if dest.exists():
            raise FileExistsError(dest)
        start = time.monotonic()
        weights = reference.weights()
        size = -1 if kind in ("dynamic", "multi") else n
        spec = {"inputs": {"x": {"shape": graphs.shape(size)}}}
        module = graphs.build(spec, weights, {"variant": kind, "max_products": 384})
        program = ai.AIProgram(module)
        if kind == "multi":
            program.set_static_shape_config("main", {f"s{i}": {"x": graphs.shape(i)} for i in (n, n + 1)})
        stamp = hashlib.sha256(f"{kind}/{n}".encode())
        for data in weights.values():
            stamp.update(data.tobytes())
        for src in [Path(__file__), *sorted(Path(graphs.__file__).parent.glob("*.py"))]:
            stamp.update(src.read_bytes())
        program.save_asset(dest)
        result = {
            "kind": kind,
            "length": n,
            "asset": dest.name,
            "ms": 1000 * (time.monotonic() - start),
            "sdk": version("coreai-core"),
            "numpy": np.__version__,
            "recipe": stamp.hexdigest(),
        }
        (root / f"{kind}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(result, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, help="empty asset directory for a single length")
    cli.add_argument("length", type=int)
    cli.add_argument("variants", nargs="+")
    args = cli.parse_args()
    generate(args.output, args.length, args.variants)

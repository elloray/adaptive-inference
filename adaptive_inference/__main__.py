import argparse
import json
from pathlib import Path
from .hardware import HardwareProfiler, publish
from .models import inventory


def main():
    parser = argparse.ArgumentParser(prog="python -m adaptive_inference")
    commands = parser.add_subparsers(dest="action", required=True)
    profile = commands.add_parser("profile")
    profile.add_argument("--cache-dir", type=Path)
    profile.add_argument("--benchmark", action="store_true")
    profile.add_argument("--refresh", action="store_true")
    profile.add_argument("--rounds", type=int, default=9)
    inspect = commands.add_parser("inspect")
    inspect.add_argument("paths", nargs="+", type=Path)
    for sub in (commands.add_parser("generate"), commands.add_parser("benchmark")):
        sub.add_argument("model", type=Path)
        sub.add_argument("prompt")
        sub.add_argument("--device", choices=["cpu", "gpu"], default="cpu",
                         help="gpu selects PyTorch MPS")
        sub.add_argument("--jit", action="store_true", help="experimental CPU FP32 only")
        sub.add_argument("--max-new-tokens", type=int, default=16)
        sub.add_argument("--memory-budget", type=int)
    commands.choices["benchmark"].add_argument("--rounds", type=int, default=3)
    for sub in commands.choices.values():
        sub.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "profile":
            result = HardwareProfiler(args.cache_dir).profile(
                benchmark=args.benchmark, refresh=args.refresh, rounds=args.rounds)
        elif args.action == "inspect":
            result = inventory(args.paths)
        elif args.action == "benchmark":
            from .benchmark import benchmark
            result = benchmark(args.model, args.prompt, args.device, args.max_new_tokens,
                               args.rounds, args.jit, args.memory_budget if args.memory_budget is not None else "auto")
        else:
            from .engine import Engine
            with Engine(args.model, devices=[args.device], jit=args.jit,
                        memory_budget=args.memory_budget if args.memory_budget is not None else "auto") as engine:
                for chunk in engine.generate(args.prompt, args.max_new_tokens):
                    print(chunk, end="", flush=True)
                print()
                result = engine.report()
        if args.output:
            publish(args.output, result)
        if args.action != "generate":
            print(json.dumps(result, indent=2, sort_keys=True))
        if args.action == "benchmark" and not result["qualified"]:
            parser.error(result["error"])
    except (ImportError, MemoryError, OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

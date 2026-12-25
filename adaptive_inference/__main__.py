import argparse
import json
from pathlib import Path
from .hardware import HardwareProfiler, publish
from .models import inventory
from .engine import DEVICES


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
    speech = commands.add_parser("transcribe", help="use a verified local Qwen3-ASR-1.7B Core AI export")
    speech.add_argument("model", type=Path)
    speech.add_argument("wav", type=Path, help="16 kHz, mono PCM16, up to 30 seconds")
    speech.add_argument("--digest", required=True, help="trusted SHA-256 of the package inventory")
    speech.add_argument("--encoder", choices=("cpu", "gpu", "ane"), default="ane",
                        help="audio encoder preference. The decoder always prefers ANE")
    generate = commands.add_parser("generate")
    generate.add_argument("--plans", type=Path, help="directory with verified request calibration")
    generate.add_argument("--goal", choices=["latency", "energy", "balanced"], default="latency")
    for sub in (generate, commands.add_parser("benchmark")):
        sub.add_argument("model", type=Path)
        sub.add_argument("prompt")
        sub.add_argument("--device", choices=(*DEVICES, "auto") if sub is generate else ["cpu", "gpu", "mps"],
                         default="auto" if sub is generate else "cpu",
                         help="gpu aliases mps. coreai-gpu and coreai-ane set system preferences")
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
        elif args.action == "transcribe":
            from adaptive_apple.qwen3_asr import Transcriber, audio_file
            from .hardware import exclusive
            pcm = audio_file(args.wav)
            with exclusive(), Transcriber(args.model, args.digest, encoders=(args.encoder,)) as asr:
                text, tokens = asr.transcribe(pcm, args.encoder)
            print(text)
            result = dict(model=args.digest, encoder=args.encoder, decoder="ane",
                          seconds=len(pcm) / 16000, tokens=len(tokens))
        elif args.action == "benchmark":
            from .benchmark import benchmark
            result = benchmark(args.model, args.prompt, args.device, args.max_new_tokens,
                               args.rounds, args.jit, args.memory_budget if args.memory_budget is not None else "auto")
        else:
            from .engine import Engine
            budget = args.memory_budget if args.memory_budget is not None else "auto"
            if args.plans:
                if args.device != "auto" or args.jit:
                    parser.error("--plans requires --device auto and no --jit")
                selected = Engine.for_request(args.model, args.prompt, args.max_new_tokens,
                                              plans=args.plans, goal=args.goal, memory_budget=budget)
            else:
                if args.goal != "latency":
                    parser.error("supply --plans to use an optimization goal")
                devices = "auto" if args.device == "auto" else [args.device]
                selected = Engine(args.model, devices=devices, jit=args.jit, memory_budget=budget)
            with selected as engine:
                for chunk in engine.generate(args.prompt, args.max_new_tokens):
                    print(chunk, end="", flush=True)
                print()
                result = engine.report()
        if args.output:
            publish(args.output, result)
        if args.action not in ("generate", "transcribe"):
            print(json.dumps(result, indent=2, sort_keys=True))
        if args.action == "benchmark" and not result["qualified"]:
            parser.error(result["error"])
    except (ImportError, MemoryError, OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

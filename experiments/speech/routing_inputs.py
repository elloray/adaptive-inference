"""Deterministic LibriSpeech splits for routing experiments.
Panayotov, Chen, Povey & Khudanpur 2015, CC BY 4.0, https://www.openslr.org/12/.
Select one independent utterance per reader. Lossless FLAC to mono PCM16.
No text or audio is included in the exported split record."""

import argparse
import hashlib
import tarfile
from collections import Counter
from pathlib import Path

from host import load, store
from librispeech import fingerprint, stream_info, transcode

ARCHIVES = {
    "dev-clean": "42e2234ba48799c1f50f24a7926300a1",
    "dev-other": "c8d0bcc9cca99d4f8b62fcc847357931",
    "test-other": "fb5a50374b501bb3bac4815ee91d3135",
}
SEED = "adaptive-routing-transfer-v3/"


def bucket(count):
    return (count // 160 + 799) // 800


def choose(pool, exclusions):
    readers = set()
    result = {}
    for kind in ("primary", "replication"):
        groups = [(4, 1), (3, 2), (2, 5), (1, 8)] if kind == "primary" else [(0, 12)]
        result[kind] = []
        for source in ARCHIVES:
            for number, needed in groups:
                eligible = sorted(
                    (key for key, n in pool[source].items() if not number or bucket(n) == number),
                    key=lambda key: fingerprint(SEED + kind + "/" + key),
                )
                for key in eligible:
                    reader = key.split("-")[0]
                    if reader in readers or reader in exclusions:
                        continue
                    result[kind].append((source, key, pool[source][key]))
                    readers.add(reader)
                    needed -= 1
                    if not needed:
                        break
                if needed:
                    raise ValueError("insufficient independent readers")
    return result


def transfer_selection(pool, exclusions):
    """Reserve one final speaker-disjoint panel after both original allocations."""
    initial = choose(pool, exclusions)
    seen = set(exclusions)
    seen.update(k.split("-")[0] for group in initial.values() for _, k, _ in group)
    chosen = []
    # Each source contributes at least one utterance in each shape. Match
    # readers globally so a rare long input is not lost to a shorter bucket.
    for source in ARCHIVES:
        slots = [4, 3, 2, 1, 1] if source != "dev-clean" else [4, 4, 4, 3, 3, 3, 2, 2, 2, 1]
        candidates = {}
        for key in sorted(pool[source], key=lambda k: fingerprint(SEED + "transfer/" + k)):
            reader = key.split("-")[0]
            if reader not in seen:
                candidates.setdefault(bucket(pool[source][key]), {}).setdefault(reader, key)

        def match(i, slots=slots, candidates=candidates, source=source):
            if i == len(slots):
                return True
            for reader, key in candidates.get(slots[i], {}).items():
                if reader in seen:
                    continue
                seen.add(reader)
                chosen.append((source, key, pool[source][key]))
                if match(i + 1):
                    return True
                chosen.pop()
                seen.remove(reader)
            return False

        if not match(0):
            raise ValueError("insufficient remaining readers")
    return {"transfer": chosen}


def gather(root, prior, excluded, *, transfer=False):
    # The publisher supplies these MD5 digests. Pin input files with SHA-256 too.
    pool = {}
    releases = {}
    for source, expected in ARCHIVES.items():
        path = root / (source + ".tar.gz")
        with path.open("rb") as f:
            if hashlib.file_digest(f, lambda: hashlib.md5(usedforsecurity=False)).hexdigest() != expected:
                raise ValueError("unexpected archive")
        with path.open("rb") as f:
            releases[source] = hashlib.file_digest(f, "sha256").hexdigest()
        available = {}
        with tarfile.open(path, mode="r|gz") as archive:
            for member in archive:
                if not (
                    member.isfile()
                    and member.name.startswith("LibriSpeech/" + source + "/")
                    and member.name.endswith(".flac")
                ):
                    continue
                key = Path(member.name).stem
                if "EN-" + key + ".wav" in prior:
                    continue
                count = stream_info(archive.extractfile(member).read(42))
                if key in available:
                    raise ValueError("duplicated recording")
                if 16000 <= count <= 480000:
                    available[key] = count
        pool[source] = available
    select = transfer_selection if transfer else choose
    return select(pool, excluded), releases


def run(root, training, history, output, private, *, transfer=False):
    original = load(training)
    excluded = {k.split("-")[1] for k in original if k.startswith("EN-")}
    prior = dict(original)
    for path in history:
        prior.update(load(path))
    consumed = {row["sha256"] for row in prior.values()}
    selection, releases = gather(root, prior, excluded, transfer=transfer)
    audio = {}
    texts = {}
    for source in ARCHIVES:
        needed = {key for group in selection.values() for src, key, _ in group if src == source}
        with tarfile.open(root / (source + ".tar.gz"), mode="r|gz") as archive:
            for item in archive:
                if not item.isfile():
                    continue
                if item.name.endswith(".trans.txt"):
                    for line in archive.extractfile(item):
                        key, words = line.decode("utf8").strip().split(" ", 1)
                        if key in needed:
                            texts[key] = words
                elif item.name.endswith(".flac") and Path(item.name).stem in needed:
                    audio[Path(item.name).stem] = archive.extractfile(item).read()
    output.mkdir(parents=True, exist_ok=False)
    for name, items in selection.items():
        folder = private / name
        chosen = [(key, audio[key], count, texts[key]) for _, key, count in items]
        manifest = transcode(chosen, folder)
        keys = ["EN-" + key + ".wav" for source, key, n in items]
        if sorted(keys) != sorted(manifest) or set(manifest).intersection(prior):
            raise ValueError("input reuse")
        rows = [manifest[k] for k in sorted(manifest)]
        hashes = [r["sha256"] for r in rows]
        if len(set(hashes)) != len(keys) or consumed.intersection(hashes):
            raise ValueError("recording overlap")
        consumed.update(hashes)
        index = {k: i for i, k in enumerate(sorted(manifest))}
        classes = [bucket(round(r["seconds"] * 16000)) for r in rows]
        order = [index[k] for k in keys]
        summary = {
            "cohort": name,
            "seed": SEED,
            "archives": releases,
            "seconds": [row["seconds"] for row in rows],
            "classes": classes,
            "readers": [fingerprint(k.split("-")[1]) for k in sorted(manifest)],
            "sources": [items[keys.index(k)][0] for k in sorted(manifest)],
            "audio": hashes,
            "order": order,
            "inputDigest": fingerprint("".join(hashes)),
            "trainingReaders": sorted(map(fingerprint, excluded)),
            "excludedAudio": sorted(row["sha256"] for row in prior.values()),
        }
        store(output / (name + ".json"), summary)
        print(
            name,
            len(rows),
            dict(Counter(classes)),
            round(sum(summary["seconds"]), 2),
            summary["inputDigest"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--history", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--transfer", action="store_true", help="Reserve a separate mixed-shape panel")
    args = parser.parse_args()
    run(args.public, args.training, args.history, args.output, args.private, transfer=args.transfer)

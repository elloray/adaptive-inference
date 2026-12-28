"""Make a separate public evaluation set. Run once after freezing the measured plan."""

import argparse
import hashlib
import re
import subprocess
import tarfile
import wave
from collections import Counter
from pathlib import Path

from host import load, store
from protocol import partition

# V. Panayotov, G. Chen, D. Povey and S. Khudanpur. LibriSpeech, 2015.
# CC BY 4.0, https://www.openslr.org/12/ and resources/12/md5sum.txt
# Transformation: select one utterance per reader, lossless FLAC to PCM16.
PUBLISHED = "42e2234ba48799c1f50f24a7926300a1"
DOMAIN = "adaptive-generalization-1/"
SPEAKERS = 40
CONFIRM_MD5 = "c8d0bcc9cca99d4f8b62fcc847357931"
CONFIRM_DOMAIN = "adaptive-confirm-1/"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def fingerprint(value):
    return hashlib.sha256(value.encode("ascii")).hexdigest()


def stream_info(encoded):
    require(
        encoded[:4] == b"fLaC" and encoded[4] & 127 == 0 and int.from_bytes(encoded[5:8], "big") == 34,
        "expected FLAC STREAMINFO",
    )
    header = int.from_bytes(encoded[18:26], "big")
    require(
        (header >> 44, ((header >> 41) & 7) + 1, ((header >> 36) & 31) + 1) == (16000, 1, 16),
        "audio format",
    )
    return header & ((1 << 36) - 1)


def selected(source, *, subset="dev-clean", release=PUBLISHED, domain=DOMAIN, accept=None):
    # The publisher's checksum identifies the input release. Also retain a SHA-256 pin.
    with source.open("rb") as stream:
        require(
            hashlib.file_digest(stream, lambda: hashlib.md5(usedforsecurity=False)).hexdigest() == release,
            "unexpected LibriSpeech archive",
        )
    keep, texts, readers = {}, {}, set()
    with tarfile.open(source, mode="r|gz") as archive:
        for record in archive:
            if not record.isfile() or not record.name.startswith(f"LibriSpeech/{subset}/"):
                continue
            if record.name.endswith(".trans.txt"):
                for line in archive.extractfile(record):
                    key, words = line.decode("utf8").strip().split(" ", 1)
                    require(key not in texts and words, "bad annotation")
                    texts[key] = words
            elif record.name.endswith(".flac"):
                who, book, name = record.name.split("/")[-3:]
                require(
                    re.fullmatch(r"\d+-\d+-\d+\.flac", name) and name.startswith(who + "-" + book + "-"),
                    "unexpected LibriSpeech filename",
                )
                key = name[:-5]
                encoded = archive.extractfile(record).read()
                samples = stream_info(encoded)
                readers.add(who)
                if 16000 <= samples <= 480000 and (accept is None or accept(samples / 16000)):
                    rank = fingerprint(domain + key)
                    if who not in keep or rank < keep[who][0]:
                        keep[who] = (rank, key, encoded, samples)
    chosen = [(key, data, n, texts[key]) for _, key, data, n in sorted(keep.values())]
    return chosen, len(readers)


def split(previous, files, *, confirm=False):
    n = len(files) if confirm else SPEAKERS
    require(n >= 20, "not enough eligible readers")
    source = partition(previous)
    old = {k.split("-")[1] for k in previous if k.startswith("EN-")}
    new = Counter(k.split("-")[1] for k in files)
    require(len(new) == len(files) == n and old and not old.intersection(new), "reader missing or reused")
    old_audio = {r["sha256"] for r in previous.values()}
    data = [files[name] for name in sorted(files)]
    keys = [r["sha256"] for r in data]
    require(len(set(keys)) == n and not old_audio.intersection(keys), "audio overlap")
    return {
        "corpus": "LibriSpeech dev-other" if confirm else "LibriSpeech dev-clean",
        "archiveMD5": CONFIRM_MD5 if confirm else PUBLISHED,
        "selection": CONFIRM_DOMAIN if confirm else DOMAIN,
        "prior": source["inputDigest"],
        "identities": sorted(map(fingerprint, new)),
        "priorReaders": sorted(map(fingerprint, old)),
        "priorAudio": [previous[key]["sha256"] for key in sorted(previous)],
        "speakers": n,
        "seconds": [row["seconds"] for row in data],
        "groups": {"evaluation": list(range(len(data)))},
        "inputDigest": fingerprint("".join(keys)),
        "audio": keys,
    }


def transcode(chosen, folder):
    folder.mkdir(parents=True, exist_ok=False)
    files = {}
    for key, encoded, count, words in chosen:
        pcm = subprocess.run(
            ["flac", "-s", "-d", "-c", "--force-raw-format", "--endian=little", "--sign=signed", "-"],
            check=True,
            input=encoded,
            capture_output=True,
        ).stdout
        require(len(pcm) == count * 2, "decoded length")
        path = folder / ("EN-" + key + ".wav")
        with wave.open(str(path), "wb") as file:
            file.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            file.writeframes(pcm)
        files[path.name] = {"seconds": count / 16000, "sha256": digest(path), "reference": words}
    store(folder / "manifest.json", files)
    return files


def main(args):
    if args.confirm:
        chosen, readers = selected(
            args.archive, subset="dev-other", release=CONFIRM_MD5, domain=CONFIRM_DOMAIN
        )
    else:
        chosen, readers = selected(args.archive)
    require(
        len(chosen) == readers and (readers >= 20 if args.confirm else readers == SPEAKERS),
        "expected one eligible clip from each reader",
    )
    folder = args.private
    files = transcode(chosen, folder)
    data = split(load(args.previous), files, confirm=args.confirm)
    store(folder / "split.json", data)
    store(
        folder / "origin.json",
        {"sourceSHA256": digest(args.archive), "splitSHA256": digest(folder / "split.json")},
    )
    print(
        data["speakers"],
        "independent speakers, seconds",
        round(sum(data["seconds"]), 3),
        data["inputDigest"],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--confirm", action="store_true", help="verify the final dev-other cohort")
    cli.add_argument("--private", required=True, type=Path)
    cli.add_argument("--previous", required=True, type=Path)
    main(cli.parse_args())

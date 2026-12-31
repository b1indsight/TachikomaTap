"""Offline Logseq evaluation. Keep all payloads and diagnostics in a private cache."""

import argparse
import contextlib
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import sysconfig
import tempfile
import traceback
from pathlib import Path

from cases import revise_decisions, select, validate
from corpus import graph, inventory
from score import TRIAL_DEPTH, report

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
MODEL_MANIFEST = HERE.parent / "shakespeare/evaluation/models.sha256"
FILES = ["sources.jsonl", "documents.jsonl", "queries.jsonl", "labels.jsonl"]


def write(path, rows):
    with path.open("x", encoding="utf8") as file:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=file)


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def freeze(root, synthetic, limit):
    """Snapshot once. Keep the scoring key separate from retrieval inputs."""
    sources, docs = inventory(HERE / "fixture" if synthetic else graph())
    if synthetic:
        cases = [(r["intent"], r["label"]) for r in read(HERE / "fixture/cases.jsonl")]
    else:
        cases = select(sources, limit)
    return save_snapshot(root, sources, docs, cases, synthetic, limit)


def revise(root, original):
    """Create a separate v2 snapshot from v1, retaining the identical corpus."""
    manifest, sources, pairs = load(original, "all", version=1)
    cases = revise_decisions(sources, pairs)
    return save_snapshot(
        root,
        sources,
        read(original / "documents.jsonl"),
        cases,
        manifest["synthetic"],
        manifest["limit"],
    )


def save_snapshot(root, sources, docs, cases, synthetic, limit):
    validate(sources, cases)
    queries, labels = zip(*cases)
    for name, rows in zip(FILES, (sources, docs, queries, labels), strict=True):
        write(root / name, rows)
    manifest = {
        "version": 2,
        "synthetic": synthetic,
        "limit": limit,
        "files": {name: digest(root / name) for name in FILES},
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return {
        "documents": len(docs),
        "blocks": sum(len(d["spans"]) for d in docs),
        "cases": len(cases),
    }


def load(root, split, *, version=2):
    """Verify the complete frozen input before selecting any split."""
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["version"] != version or manifest["files"] != {
        n: digest(root / n) for n in FILES
    }:
        raise ValueError("Changed snapshot")
    pairs = list(
        zip(read(root / "queries.jsonl"), read(root / "labels.jsonl"), strict=True)
    )
    sources = read(root / "sources.jsonl")
    validate(sources, pairs)
    selected = [(q, l) for q, l in pairs if split == "all" or l["split"] == split]
    if not selected:
        raise ValueError("Empty selection")
    return manifest, sources, selected


def measure(root, output, inputs, models, selection, trial):
    """Use local weights and a fresh cluster. A short alias fits Unix socket paths."""
    for line in MODEL_MANIFEST.read_text().splitlines():
        expected, name = line.split()
        if digest(models / Path(name).relative_to("models")) != expected:
            raise ValueError("Model checksum failed")
    (output / "models").symlink_to(models, target_is_directory=True)
    (output / "documents.jsonl").symlink_to(root / "documents.jsonl")
    write(output / "intents.jsonl", (q for q, _ in inputs))
    lib = sysconfig.get_config_var("LIBDIR")
    env = dict(
        os.environ,
        LOGSEQ_SELECTION=selection,
        LOGSEQ_TRIAL=trial or "",
        PYTHONPATH=sysconfig.get_path("purelib"),
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HOME=str(output / "hf"),
        PYTHONNOUSERSITE="1",
        DYLD_FALLBACK_LIBRARY_PATH=lib,
        LD_LIBRARY_PATH=lib,
    )
    with tempfile.TemporaryDirectory(dir=Path.home()) as short:
        alias = Path(short) / "pg"
        alias.symlink_to(output, target_is_directory=True)
        env["TMPDIR"] = str(alias)
        with (output / "worker.log").open("xb") as log:
            subprocess.run(
                [ROOT / "target/release/examples/logseq"],
                cwd=output,
                env=env,
                stdout=log,
                stderr=log,
                check=True,
            )


def private_directory(name):
    """Reject redirecting links and existing runs before opening any output."""
    if not re.fullmatch("[A-Za-z0-9_-]+", name):
        raise ValueError("Invalid cache name")
    path = ROOT / ".cache" / str(datetime.date.today()) / ("logseq-" + name)
    if (
        path.resolve() != path
        or subprocess.run(
            ["git", "check-ignore", "-q", str(path)], check=False, cwd=ROOT
        ).returncode
    ):
        raise ValueError("Expected an ignored cache directory")
    path.mkdir(parents=True, mode=0o700)
    return path


def selection_id(snapshot, split, trial):
    """Keep the original v2 binding for historical runs without trials."""
    binding = f"{snapshot}:{split}"
    if trial:
        binding += f":{trial}"
    return hashlib.sha256(binding.encode()).hexdigest()


def read_run(directory, snapshot, inputs):
    if (directory / "snapshot.sha256").read_text() != snapshot:
        raise ValueError("Snapshot mismatch")
    if read(directory / "intents.jsonl") != [q for q, _ in inputs]:
        raise ValueError("Intent mismatch")
    return read(directory / "results.jsonl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze_cmd = commands.add_parser("freeze")
    freeze_cmd.add_argument("--synthetic", action="store_true")
    freeze_cmd.add_argument("--limit", type=int, default=12)
    revise_cmd = commands.add_parser("revise")
    revise_cmd.add_argument("--from-v1", type=Path, required=True)
    run = commands.add_parser("run")
    run.add_argument("--models", type=Path, required=True)
    replay = commands.add_parser("replay")
    replay.add_argument("--results", type=Path, required=True)
    replay.add_argument(
        "--control", type=Path, help="Verified control trial for paired recall"
    )
    replay.add_argument(
        "--legacy-v1",
        action="store_true",
        help="Allow unbound v1 result rows for a v1 snapshot only",
    )
    for command in (run, replay):
        command.add_argument(
            "--split", choices=["dev", "holdout", "all"], default="dev"
        )
        command.add_argument("--trial", choices=TRIAL_DEPTH)
        command.add_argument("--snapshot", type=Path, required=True)
    for command in (run, freeze_cmd, replay, revise_cmd):
        command.add_argument("--name", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    output = private_directory(args.name)
    print("Private artifacts", output.relative_to(ROOT), flush=True)
    with (output / "diagnostic.log").open("x") as log, contextlib.redirect_stderr(log):
        try:
            if args.command == "freeze":
                if args.limit < 1:
                    raise ValueError("Expected a positive sample limit")
                summary = freeze(output, args.synthetic, args.limit)
            elif args.command == "revise":
                summary = revise(output, args.from_v1.resolve())
            else:
                root = args.snapshot.resolve()
                legacy = args.command == "replay" and args.legacy_v1
                if legacy and args.trial:
                    raise ValueError("Trials require v2")
                manifest, sources, inputs = load(
                    root, args.split, version=1 if legacy else 2
                )
                if legacy:
                    print(
                        "Warning: v1 has no per-row intent binding. Result order cannot be verified."
                    )
                snapshot = digest(root / "manifest.json")
                selection = selection_id(snapshot, args.split, args.trial)
                control = None
                if args.command == "run":
                    results = output
                    (output / "snapshot.sha256").write_text(snapshot)
                    measure(
                        root,
                        output,
                        inputs,
                        args.models.resolve(),
                        selection,
                        args.trial,
                    )
                else:
                    results = args.results
                    if args.control:
                        control = (
                            read_run(args.control, snapshot, inputs),
                            selection_id(snapshot, args.split, "control"),
                        )
                summary = report(
                    sources,
                    inputs,
                    read_run(results, snapshot, inputs),
                    control=control,
                    selection=None if legacy else selection,
                    trial=args.trial,
                )
                if args.trial:
                    summary["trial"] = args.trial
                summary["synthetic"] = manifest["synthetic"]
                (output / "summary.json").write_text(json.dumps(summary, indent=2))
        except Exception:  # noqa: BLE001 - all tracebacks can contain private data
            traceback.print_exc(file=log)
            return 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

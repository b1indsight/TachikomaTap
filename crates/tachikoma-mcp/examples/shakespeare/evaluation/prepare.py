"""Fetch pinned data and turn the complete Moby XML plays into MCP save requests."""

import hashlib
import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("SHAKESPEARE_DATA", "target/shakespeare"))
REPOS = {
    "embed": "google/embeddinggemma-2/resolve/f9972ac22e696a105c482202646979e33e4b5a1e",
    "rerank": "jinaai/jina-reranker-v3.5/resolve/e8a93f33f0b22108f8c2364f8484ce3422552fbc",
}


def fetch(path, url, checksum):
    """Reuse verified files. Never load a partial checkpoint or an unpinned revision."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + ".part")
        print("Fetching", path, file=sys.stderr, flush=True)
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--connect-timeout",
                "20",
                "--output",
                part,
                url,
            ],
            check=True,
        )
    else:
        part = path
    with part.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != checksum:
            raise ValueError(f"Checksum mismatch: remove {part} and retry")
    if part != path:
        part.replace(path)


def sections(path):
    """Retain special sections and count dialogue lines in play order."""
    root = ET.parse(path).getroot()
    title = root.findtext("TITLE")
    line_no = section_no = 0
    act = None
    for section in root.iter():
        if section.tag in ("ACT", "INDUCT"):
            act = section.findtext("TITLE")
        speeches = section.findall("SPEECH")
        if not speeches:
            continue
        section_no += 1
        scene = " ".join(part for part in (act, section.findtext("TITLE")) if part)
        heading = f"{title} | {scene}" if scene else title
        spans, texts = [], []
        end = 0
        for speech in speeches:
            lines = []
            for line in speech.findall("LINE"):
                # The tail after an inline stage direction belongs to the speaker.
                lines.append(
                    (
                        (line.text or "") + "".join(child.tail or "" for child in line)
                    ).strip()
                )
            text = "\n".join(lines)
            if not text.strip():
                raise ValueError(f"Empty speech in {path}")
            line_no += len(lines)
            texts.append(text)
            end += len(text.encode()) + 1
            speakers = [x.text for x in speech.findall("SPEAKER")]
            speaker = ", ".join(filter(None, speakers)) or "unknown"
            spans.append(
                {
                    "end": end - 1,
                    "heading_path": f"{heading} | Speaker: {speaker}",
                    "metadata": {
                        "speakers": speakers,
                        "first_line": line_no - len(lines) + 1,
                        "last_line": line_no,
                    },
                }
            )
        yield {
            "namespace": "shakespeare-eval",
            "agent_id": "reader",
            "source_id": f"{path.stem}:{section_no}",
            "title": heading,
            "metadata": {
                "play": title,
                "act": act,
                "section": section.findtext("TITLE"),
                "kind": section.tag,
            },
            "content": "\n".join(texts),
            "spans": spans,
        }


def corpus(root):
    """Rebuild canonical save requests from the checksum-pinned XML files."""
    documents = []
    for line in (HERE / "plays.sha256").read_text().splitlines():
        checksum, name = line.split()
        path = root / "bosak" / name
        fetch(
            path, "https://www.ibiblio.org/xml/examples/shakespeare/" + name, checksum
        )
        documents.extend(sections(path))
    totals = (
        len({doc["source_id"] for doc in documents}),
        len({doc["metadata"]["play"] for doc in documents}),
        sum(len(doc["spans"]) for doc in documents),
        sum(len(doc["content"].split("\n")) for doc in documents),
        sum(
            len(re.findall(r"[A-Za-z]+(?:['-][A-Za-z]+)*", doc["content"]))
            for doc in documents
        ),
    )
    if totals != (771, 37, 31014, 107791, 811350):
        raise ValueError(f"Incomplete corpus: {totals}")
    return documents


def prepare():
    """Write the verified requests and fetch the pinned model files."""
    documents = corpus(DATA)
    with (DATA / "sections.jsonl").open("w", encoding="utf8") as output:
        for doc in documents:
            print(json.dumps(doc, ensure_ascii=False), file=output)
    for line in (HERE / "models.sha256").read_text().splitlines():
        checksum, relative = line.split()
        _, folder, name = relative.split("/")
        fetch(
            DATA / relative, f"https://huggingface.co/{REPOS[folder]}/{name}", checksum
        )


if __name__ == "__main__":
    prepare()

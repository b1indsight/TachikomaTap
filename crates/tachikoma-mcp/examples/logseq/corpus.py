"""Read a local Logseq Markdown graph without resolving links or executing markup."""

import datetime as dt
import os
import re
import stat
from contextlib import contextmanager
from pathlib import Path

DEFAULTS = {"parent": 4096, "child": 768, "overlap": 64}


@contextmanager
def directory(path):
    """Open each component relative to its verified parent, including the graph root."""
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("Expected an absolute path without traversal")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open("/", flags)
    try:
        for part in path.parts[1:]:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def graph():
    """Decode the unique local graph marker by name only."""
    prefix = "logseq_local_"
    suffix = os.environ["LOGSEQ_MARKER_SUFFIX"]
    if not re.fullmatch(r"[^+/]+\+\+[^+/]+\.transit", suffix):
        raise ValueError("Expected two final components of the local marker")
    with directory(Path.home() / ".logseq/graphs") as fd:
        (marker,) = [
            name
            for name in os.listdir(fd)
            if name.startswith(prefix + "++")
            and name.endswith("++" + suffix)
            and stat.S_ISREG(os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode)
        ]
    return Path(marker[len(prefix) : -len(".transit")].replace("++", "/"))


def markdown(root):
    """Only top-level regular visible files are in scope."""
    for kind in ("pages", "journals"):
        with directory(root / kind) as fd:
            for name in sorted(os.listdir(fd)):
                if name.startswith(".") or not name.lower().endswith(".md"):
                    continue
                info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    continue
                file = os.open(
                    name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd
                )
                with os.fdopen(file, encoding="utf-8-sig") as source:
                    if not os.path.samestat(info, os.fstat(file)):
                        raise ValueError("File changed during inventory")
                    yield kind, name[:-3], source.read()


def journal_date(title):
    """Never infer a decision date from a filesystem timestamp."""
    try:
        return dt.date.fromisoformat(title.replace("_", "-")).isoformat()
    except ValueError:
        return None


def blocks(text):
    """Parse indented bullets, retaining continuation lines and fenced code."""
    stack = []
    rows = []
    fence = None
    for line_no, line in enumerate(text.splitlines(), 1):
        match = re.match(r"^(\s*)[-*+]\s+(.*)", line)
        if match and not fence:
            indent = len(match[1].expandtabs(4))
            while stack and stack[-1][0] >= indent:
                stack.pop()
            rows.append(
                {"line": line_no, "parents": [i for _, i in stack], "text": match[2]}
            )
            stack.append((indent, len(rows) - 1))
        elif rows:
            rows[-1]["text"] += "\n" + line
        elif line.strip():
            rows.append({"line": line_no, "parents": [], "text": line})
        stripped = (match[2] if match and not fence else line).lstrip()
        if fence and stripped.startswith(fence):
            fence = None
        elif not fence and stripped.startswith(("```", "~~~")):
            fence = stripped[:3]
    for row in rows:
        row["text"] = row["text"].strip()
        row["refs"] = re.findall(r"\[\[([^\[\]\n]+)\]\]", row["text"])
    return rows


def exclusion(body):
    if not body:
        return "empty"
    if "\0" in body:
        return "nul"
    if "<|" in body:
        return "reserved"
    if len(body) > 300:
        return "long"
    return None


def document(source, bodies, spans):
    """Render one save identically at freeze time and during corpus comparisons."""
    return {
        "namespace": "logseq",
        "source_id": source["source"],
        "title": source["title"],
        "agent_id": "local",
        "metadata": {k: source[k] for k in ("kind", "date")},
        "content": "\n".join(bodies),
        "spans": spans,
    }


def inventory(root):
    """Freeze original block coordinates alongside one-based searchable span IDs."""
    sources = []
    documents = []
    for number, (kind, title, text) in enumerate(markdown(root)):
        rows = blocks(text)
        sid = f"d{number:04}"
        date = journal_date(title) if kind == "journals" else None
        source = {
            "source": sid,
            "title": title,
            "blocks": rows,
            "kind": kind,
            "date": date,
        }
        sources.append(source)
        spans = []
        chunks = []
        end = -1
        for row in rows:
            body = row["text"]
            if exclusion(body):
                continue
            path = [title] + [rows[i]["text"][:60] for i in row["parents"][-3:]]
            heading = " / ".join(path)
            if "\0" in heading:
                continue
            end += 1 + len(body.encode())
            spans.append(
                {
                    "end": end,
                    "heading_path": heading,
                    "metadata": {"line": row["line"], "refs": row["refs"]},
                }
            )
            chunks.append(body)
            row["id"] = f"{sid}:{len(spans)}"
        if chunks:
            documents.append(document(source, chunks, spans))
    return sources, documents


def tree_spans(source, locations):
    """Keep one search unit per bullet and expand only its own outline branch."""
    blocks = source["blocks"]
    # A reverse traversal sizes subtrees without recursion limits. Count the
    # separator following each included node, except at the end of a branch.
    sizes = [0] * len(blocks)
    for row in reversed(locations):
        i = row["index"]
        if "skip" not in row:
            sizes[i] += len(blocks[i]["text"]) + 1
        if row["parents"]:
            sizes[row["parents"][-1]] += sizes[i]

    spans = []
    branch = None
    for row in locations:
        if "skip" in row:
            continue
        i = row["index"]
        ancestors = row["parents"]
        # Over-budget roots stand alone. Descend into each child subtree
        # independently, including when an intermediate node was excluded.
        if branch not in ancestors:
            branch = i if sizes[i] - 1 <= DEFAULTS["parent"] else None
        path = [source["title"]]
        for parent in ancestors[-3:]:
            text = blocks[parent]["text"]
            if exclusion(text) in (None, "long"):
                path.append(text[:60])
        spans.append(
            {
                "end": row["end"],
                "heading_path": " / ".join(path),
                "metadata": {
                    "line": row["line"],
                    "parent_lines": [blocks[p]["line"] for p in ancestors],
                    "branch_line": blocks[branch if branch is not None else i]["line"],
                    "refs": blocks[i]["refs"],
                },
            }
        )
    return spans


def project(sources, frozen, arm):
    """Map block occurrences to submitted bytes without reading judgments."""
    documents = []
    coordinates = []
    originals = {doc["source_id"]: doc for doc in frozen}
    for source in sources:
        sid = source["source"]
        original = originals.pop(sid, None)
        spans = original["spans"] if original else []
        baseline = []
        bodies = []
        first = len(coordinates)
        cursor = 0
        for index, block in enumerate(source["blocks"]):
            body = block["text"]
            row = {
                "source": sid,
                "index": index,
                "line": block["line"],
                "parents": block["parents"],
            }
            coordinates.append(row)
            if "id" in block:
                position = len(baseline)
                start = spans[position - 1]["end"] + 1 if position else 0
                if (
                    position >= len(spans)
                    or block["id"] != f"{sid}:{position + 1}"
                    or spans[position]["end"] != start + len(body.encode())
                    or spans[position]["metadata"]["line"] != block["line"]
                ):
                    raise ValueError("Inconsistent frozen span")
                baseline.append(body)
                row["id"] = block["id"]
            else:
                reason = exclusion(body)
                if arm not in ("recursive", "tree") or reason != "long":
                    row["skip"] = reason or "unindexed"
                    continue
            end = cursor + len(body.encode())
            row.update(start=cursor, end=end)
            cursor = end + 1
            bodies.append(body)
        if len(baseline) != len(spans) or (
            original and document(source, baseline, spans) != original
        ):
            raise ValueError("Inconsistent frozen document")
        if bodies:
            if arm == "tree":
                spans = tree_spans(source, coordinates[first:])
            elif arm != "spans":
                spans = []
            documents.append(document(source, bodies, spans))
    if originals or len(frozen) != len({d["source_id"] for d in frozen}):
        raise ValueError("Unmatched frozen document")
    return documents, coordinates

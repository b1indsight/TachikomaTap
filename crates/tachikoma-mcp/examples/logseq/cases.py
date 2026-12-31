"""Deterministic, weakly supervised queries. No model output enters selection."""

import hashlib
import re
from collections import Counter, defaultdict
from itertools import combinations

# Query for a relation, never copy its object or the surrounding sentence.
RELATIONS = [
    ("失败|报错|错误|故障", "哪里出了问题"),
    ("原因|因为|导致", "提到了什么因果关系"),
    ("优化|改善|提升", "有哪些改进"),
    ("配置|设置", "要怎么设定"),
    ("限制|缺点|不足", "有什么局限"),
    ("支持|功能|实现", "能做哪些事"),
    ("测试|验证|检查", "怎样确认效果"),
    ("成本|价格|费用", "要花多少钱"),
    ("安装|部署", "怎样把它装起来"),
    ("区别|相比|对比", "和其他方案有什么不同"),
    ("更新|升级|调整", "有什么新变化"),
]
DECISION = re.compile(
    "改为|换成|决定|改成|选择|不再|采用|喜欢|偏好|习惯|放弃|改用|打算|计划|倾向|准备"
)
TOKEN = re.compile(r"(?<![\w.-])[A-Za-z][A-Za-z0-9_-]{2,29}(?![\w-]|\.[\w-])", re.ASCII)
SCENES = (
    "decision",
    "latest_mention",
    "cross_page",
    "cross_block",
    "metadata",
    "semantic",
    "exact",
    "no_answer",
    "update",
)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def shingles(text):
    text = re.sub(r"\W", "", text.casefold())
    return {text[i : i + 4] for i in range(len(text) - 3)}


def eligible(row):
    text = row["text"]
    return (
        "id" in row
        and "http" not in text
        and "::" not in text
        and re.search("[一-龥]{4}", text)
        and len(text) >= 15
    )


def topics(text):
    """Match each topic once per block for both fresh and revised questions."""
    return {token.casefold() for token in TOKEN.findall(text)}


def decision_evidence(rows):
    """Resolve chronological neighbors before checking suitability as evidence."""
    journals = [r for r in rows if r["kind"] == "journals"]
    if any(not r["date"] for r in journals):
        return None
    dated = sorted(journals, key=lambda r: r["date"])
    decisions = [row for row in dated if DECISION.search(row["text"])]
    if not decisions:
        return None
    last = decisions[-1]
    prior = [row for row in dated if row["date"] < last["date"]]
    pair = [prior[-1], last] if prior else [last, dated[-1]]
    if pair[0]["date"] == pair[1]["date"] or not all(map(eligible, pair)):
        return None

    # Stable date sorting preserves journal order. Never infer a same-day
    # order across files or when the source lines cannot establish it.
    qualifier = ""
    for endpoint in pair:
        day = [row for row in dated if row["date"] == endpoint["date"]]
        if len(day) > 1:
            lines = [row.get("line") for row in day]
            if (
                len({r["source"] for r in day}) != 1
                or None in lines
                or lines != sorted(set(lines))
            ):
                return None
            qualifier = "同日有多条时按日志从上到下，取最后一条打算或取舍，另一天取最后一次提及。"
    return pair, bool(prior), qualifier


def revise_decisions(sources, cases):
    """Keep v1 splits and evidence, disambiguating only ordered same-day ties."""
    anchors = {
        label["anchor"]
        for _, label in cases
        if label["scene"] == "decision" and "anchor" in label
    }
    mentions = defaultdict(list)
    for source in sources:
        if source["kind"] != "journals":
            continue
        for row in source["blocks"]:
            for anchor in anchors & topics(row["text"]):
                mentions[anchor].append(
                    dict(
                        row,
                        date=source["date"],
                        source=source["source"],
                        kind=source["kind"],
                    )
                )

    kept = []
    for intent, label in cases:
        if label["scene"] == "decision" and "anchor" in label:
            choice = decision_evidence(mentions[label["anchor"]])
            if not choice or [r["id"] for r in choice[0]] != label["gold"]:
                continue
            intent = {**intent, "query": intent["query"] + choice[2]}
        kept.append((intent, label))
    return kept


def proposals(anchor, rows, absent):
    """Enumerate only intents with an explicit local support or absence predicate."""

    def ask(scene, query, gold, kind=None, old=()):
        return (
            scene,
            {"query": query, "metadata": {"kind": kind} if kind else {}},
            [r["id"] for r in gold],
            [r["id"] for r in old],
        )

    if len(rows) == 1 and eligible(rows[0]):
        (row,) = rows
        yield ask("exact", f"帮我找出提到 {anchor} 的那条记录。", rows)
        for pattern, phrase in RELATIONS:
            if re.search(pattern, row["text"]) and phrase not in row["text"]:
                yield ask("semantic", f"关于 {anchor}，笔记里{phrase}？", rows)
                break
        if absent:
            yield ask(
                "no_answer",
                f"限定在这个范围里，哪条记录明确写到了 {anchor}？",
                [],
                absent,
            )
        return

    for kind in ("pages", "journals"):
        scoped = [r for r in rows if r["kind"] == kind]
        if (
            len(scoped) == 1
            and len(rows) > 1
            and eligible(scoped[0])
            and any("id" in r and r["kind"] != kind for r in rows)
        ):
            yield ask(
                "metadata", f"只看指定范围，{anchor} 是怎么被提到的？", scoped, kind
            )
    if len(rows) == 2 and all(map(eligible, rows)):
        scene = (
            "cross_page" if rows[0]["source"] != rows[1]["source"] else "cross_block"
        )
        yield ask(scene, f"请汇总两处关于 {anchor} 的记录，各自说了什么？", rows)

    choice = decision_evidence(rows)
    if choice:
        pair, previous, qualifier = choice
        query = (
            f"日志里关于 {anchor} 最近有什么打算或取舍？上回在另一天提到它时说了什么？"
            if previous
            else f"日志里关于 {anchor} 有什么打算或取舍？后来最后一次记录了什么？"
        )
        yield ask("decision", query + qualifier, pair, "journals")
    dated = sorted((r for r in rows if r["date"]), key=lambda r: r["date"])
    if len(dated) < 2 or len({r["date"] for r in dated}) != len(dated):
        return
    if all(map(eligible, dated)):
        yield ask(
            "latest_mention",
            f"最近一次在日志里提到 {anchor} 时说了什么？",
            dated[-1:],
            "journals",
            dated[:-1],
        )


def select(sources, limit):
    """Reserve disjoint answer sources and anchors, then split without using scores."""
    index = defaultdict(list)
    titles = {s["title"].casefold() for s in sources}
    scoped_text = defaultdict(list)
    for source in sources:
        kind = source["kind"]
        scoped_text[kind].append(source["title"])
        for row in source["blocks"]:
            scoped_text[kind].append(row["text"])
            for key in sorted(topics(row["text"])):
                index[key].append(
                    dict(
                        **row,
                        kind=kind,
                        source=source["source"],
                        date=source["date"],
                        title=source["title"],
                    )
                )
    scoped_text = {
        kind: "\n".join(text).casefold() for kind, text in scoped_text.items()
    }
    options = defaultdict(list)
    for key in sorted(index, key=digest):
        rows = index[key]
        if key in titles or len(rows) > 80 or not any(map(eligible, rows)):
            continue
        anchor = next(t for t in TOKEN.findall(rows[0]["text"]) if t.casefold() == key)
        if anchor.islower() and len(anchor) < 4:
            continue
        other = "journals" if rows[0]["kind"] == "pages" else "pages"
        absent = other if key not in scoped_text.get(other, "") else None
        for scene, intent, gold, old in proposals(anchor, rows, absent):
            witnesses = [
                r for r in rows if "id" in r and (not gold or r["id"] in gold + old)
            ]
            if any(key in r["title"].casefold() for r in witnesses):
                continue
            options[scene].append((intent, gold, old, witnesses, key))

    used = set()
    anchors = set()
    previous = []
    cases = []
    counts = Counter()
    for scene in SCENES:
        for intent, gold, old, rows, key in options[scene]:
            ids = {r["source"] for r in rows}
            if used & ids or key in anchors:
                continue
            current = [shingles(r["text"]) for r in rows]
            pairs = list(combinations(current, 2)) + [
                (a, b) for a in current for b in previous
            ]
            if any(len(a & b) >= 0.65 * len(a | b) for a, b in pairs):
                continue
            previous.extend(current)
            used.update(ids)
            anchors.add(key)
            split = "holdout" if counts[scene] % 3 == 1 else "dev"
            cases.append(
                (
                    intent,
                    {
                        "scene": scene,
                        "split": split,
                        "gold": gold,
                        "old": old,
                        "anchor": key,
                        "witnesses": [r["id"] for r in rows],
                    },
                )
            )
            counts[scene] += 1
            if counts[scene] >= limit:
                break
    return sorted(cases, key=lambda pair: digest(pair[0]["query"]))


def validate(sources, cases):
    """Check evidence against the frozen text, independent of retrieval success."""
    evidence = {b["id"]: (s, b) for s in sources for b in s["blocks"] if "id" in b}
    splits = {}
    for intent, label in cases:
        gold = label["gold"]
        old = label.get("old", [])
        kind = intent["metadata"].get("kind")
        scene = label["scene"]
        if (
            set(intent) != {"query", "metadata"}
            or not intent["query"].strip()
            or scene not in SCENES
            or label["split"] not in ("dev", "holdout")
            or (not gold) != (scene == "no_answer")
            or len(set(gold + old)) != len(gold + old)
        ):
            raise ValueError("Invalid question or key")
        for item in label.get("witnesses", gold + old):
            source, block = evidence[item]
            if splits.setdefault(source["source"], label["split"]) != label["split"]:
                raise ValueError("Shared evidence source across splits")
            if "anchor" in label and label["anchor"] not in block["text"].casefold():
                raise ValueError("Missing local witness")
        if kind and any(evidence[item][0]["kind"] != kind for item in gold + old):
            raise ValueError("Out-of-scope evidence")
        if scene == "no_answer" and "anchor" in label:
            for source in sources:
                if source["kind"] == kind and any(
                    label["anchor"] in t.casefold()
                    for t in [source["title"], *(r["text"] for r in source["blocks"])]
                ):
                    raise ValueError("Counterexample to absence")
        if scene in ("latest_mention", "update") and (
            not old
            or any(evidence[i][0]["date"] >= evidence[gold[0]][0]["date"] for i in old)
        ):
            raise ValueError("Invalid temporal evidence")

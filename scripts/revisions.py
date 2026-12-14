"""The "Revisions after the project tags" block of RESULTS.md, generated from git (make results).

One line per commit made after each project tag (the tags are never moved): its hash (7 hex digits,
fixed), its subject, and whether it changed any number, decided from the commit's own diff
against its parent:
  - a value in a results/*.json file that differs, at a path present in both versions (a numeric
    leaf whose value differs, or a string leaf that lost a number it held), or
  - a number that disappeared from a generated block of README.md or RESULTS.md (multiset of the
    block's numbers before minus after: a changed, re-rounded or dropped figure).
Commit hashes (7-40 hex digits, at least one a-f) are not numbers.
Numbers in new files, new keys, new blocks or new rows count as added, not changed. Numbers are
attributed to a project by file and block prefix (mp_ = Project 1, ax_ = Project 3, vit_ =
Project 4, anything else = Project B). The block itself is left out of the comparison, and a commit
whose only change is this block is not listed: a file cannot hold its own commit's hash, so after a
commit the list is refreshed by a follow-up commit that changes nothing else.
"""
import json
import re
import subprocess
from collections import Counter

TAGS = ("project-b-final", "project-1-final", "project-3-final", "project-4-final")
DOCS = ("README.md", "RESULTS.md")
NAME = "revisions"
PREFIX = (("mp_", "Project 1"), ("ax_", "Project 3"), ("vit_", "Project 4"))
NUM = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")
# a commit hash (7-40 hex digits with a letter in it) is not a number: without this, the leading
# digits of a hash such as "926b63d" would count as 926, and a hash update as a changed figure
HEXID = re.compile(r"(?<![\w.])(?=[0-9a-f]*[a-f])[0-9a-f]{7,40}(?!\w)")
BLOCK = re.compile(r"<!-- BEGIN:(\w+) -->\n(.*?)<!-- END:\1 -->", re.S)
HASH = 7


def git(*args, ok=(0,)):
    r = subprocess.run(["git", *args], capture_output=True, text=True)
    if r.returncode not in ok:
        raise SystemExit(f"revisions: git {' '.join(args)} failed: {r.stderr.strip()[:200]}")
    return r.stdout if r.returncode == 0 else None


def show(rev, path):
    return git("show", f"{rev}:{path}", ok=(0, 128))


def nums(text):
    return [t.rstrip(",") for t in NUM.findall(HEXID.sub(" ", text))]


def project(name):
    base = name.rsplit("/", 1)[-1]
    return next((p for pre, p in PREFIX if base.startswith(pre)), "Project B")


def leaves(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f"{path}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{path}/{i}")
    elif isinstance(x, bool) or x is None:
        return
    elif isinstance(x, (int, float)):
        yield path, x
    elif isinstance(x, str) and nums(x):
        yield path, tuple(nums(x))


def lost(old, new):
    """True if the leaf value old is not kept in new: a different number, or a number gone from a string."""
    if isinstance(old, tuple) and isinstance(new, tuple):
        return bool(Counter(old) - Counter(new))
    return old != new


def blocks(text):
    return {m.group(1): m.group(2) for m in BLOCK.finditer(text or "") if m.group(1) != NAME}


def strip_self(text):
    return BLOCK.sub(lambda m: "" if m.group(1) == NAME else m.group(0), text or "")


def changes(c):
    """Per project: (results values changed, shown numbers removed, anything added), and where."""
    parent = f"{c}^"
    files = [f for f in git("diff", "--name-only", parent, c).splitlines() if f]
    out = {}

    def hit(proj, kind, where, n=1):
        e = out.setdefault(proj, {"results": 0, "text": 0, "added": False, "where": []})
        if kind == "added":
            e["added"] = True
            return
        e[kind] += n
        if where not in e["where"]:
            e["where"].append(where)

    for f in files:
        if f.startswith("results/") and f.endswith(".json"):
            old, new = show(parent, f), show(c, f)
            if new is None:
                continue
            if old is None:
                hit(project(f), "added", f)
                continue
            try:
                a, b = dict(leaves(json.loads(old))), dict(leaves(json.loads(new)))
            except ValueError:
                continue
            # a numeric leaf changed if its value differs; a string leaf if a number in it disappeared
            diff = [k for k in a if k in b and lost(a[k], b[k])]
            if diff:
                hit(project(f), "results", f.split("/", 1)[1], len(diff))
            if any(k not in a or lost(b[k], a[k]) for k in b):
                hit(project(f), "added", f)
        elif f in DOCS:
            a, b = blocks(show(parent, f)), blocks(show(c, f))
            for name in sorted(set(a) | set(b)):
                na, nb = Counter(nums(a.get(name, ""))), Counter(nums(b.get(name, "")))
                gone = sum((na - nb).values())
                if gone:
                    hit(project(name), "text", name, gone)
                if nb - na:
                    hit(project(name), "added", name)
    only_self = (files == ["RESULTS.md"]
                 and strip_self(show(parent, "RESULTS.md")) == strip_self(show(c, "RESULTS.md")))
    return out, only_self


def verdict(ch):
    hits = {p: e for p, e in ch.items() if e["results"] or e["text"]}
    if not hits:
        return "numbers: none changed" + ("; some added" if any(e["added"] for e in ch.values()) else "")
    parts = []
    for p, e in sorted(hits.items()):
        what = []
        if e["results"]:
            what.append(f"{e['results']} results/ value{'s' * (e['results'] != 1)}")
        if e["text"]:
            what.append(f"{e['text']} shown number{'s' * (e['text'] != 1)}")
        parts.append(f"{p}: {' and '.join(what)} ({', '.join(e['where'][:4])}{', ...' if len(e['where']) > 4 else ''})")
    return "numbers: changed, " + "; ".join(parts)


def block(_d=None):
    tags = [t for t in TAGS if git("rev-parse", "-q", "--verify", f"refs/tags/{t}", ok=(0, 1))]
    lines = ["Generated from `git log` by `scripts/revisions.py` (`make results`); the tags are not moved. "
             "A number counts as changed if a value in a `results/*.json` file differs from the commit's parent, "
             "or a number disappeared from a generated block of README.md or RESULTS.md (a changed, re-rounded "
             "or dropped figure); new files, keys, rows and blocks count as added. Commits that only refresh "
             "this list are not listed (a file cannot hold its own commit's hash)."]
    for i, t in enumerate(tags):
        end = tags[i + 1] if i + 1 < len(tags) else "HEAD"
        log = git("log", "--reverse", "--format=%H%x09%s", f"{t}..{end}").splitlines()
        rows = []
        for ln in log:
            h, subj = ln.split("\t", 1)
            ch, only_self = changes(h)
            if not only_self:
                rows.append(f"- `{h[:HASH]}` {subj} — {verdict(ch)}")
        tag_c = git("rev-list", "-n", "1", t).strip()[:HASH]
        lines.append("")
        lines.append(f"**After `{t}`** (`{tag_c}`)" + (f", up to `{end}`" if end != "HEAD" else "")
                     + f": {len(rows)} commit{'s' * (len(rows) != 1)}")
        lines.append("")
        lines += rows or ["- none"]
    return "\n".join(lines)


if __name__ == "__main__":
    print(block())

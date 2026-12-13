#!/usr/bin/env python3
"""Recount the bloat index: source lines a year ago and now, per repo.

    python count.py RATCHET_SCRIPT REPOS_FILE OUT_JSON

RATCHET_SCRIPT is scripts/code_growth.py from github.com/krishansubudhi/ratchet.
Which files count and how lines are counted come from that script (counts(),
MAX_BYTES and its line rule). This file adds two skip rules (generated headers,
translation and fixture directories) and decides the two dates, how to fetch
them cheaply, and which directory grew most. Stdlib and git only.
"""

import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import date, timedelta

# Extra rules on top of code_growth.counts(): a generated header in the first
# 10 lines, and translation tables or test fixtures by directory name.
GEN = re.compile(
    r"@generated|do not edit|auto-?generated|automatically generated"
    r"|^\W*generated (by|from)\b|\b(file|code) (is |was )?(auto-?)?generated\b",
    re.I,
)
SKIP_DIRS = {"i18n", "l10n", "locale", "locales", "__fixtures__"}


def generated(body):
    return any(GEN.search(l) for l in body.decode("utf-8", "replace").splitlines()[:10])


def extra_skip(path):
    return any(d in SKIP_DIRS for d in path.lower().split("/")[:-1])


def load(path):
    spec = importlib.util.spec_from_file_location("code_growth", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def git(repo, *args, data=None):
    return subprocess.run(
        ["git", "-C", repo, *args], input=data, capture_output=True, check=True
    ).stdout


def lines(body):
    # Same rule as code_growth.measure(): binary files count 0, a last line
    # without a trailing newline counts.
    if b"\0" in body[:8000]:
        return 0
    return body.count(b"\n") + int(bool(body) and not body.endswith(b"\n"))


def tree(cg, repo, sha):
    """{path: lines} for every file the ratchet script counts at sha, minus
    generated files and skipped directories."""
    files = {}
    for rec in git(repo, "ls-tree", "-r", "-l", "-z", sha).split(b"\0"):
        if not rec:
            continue
        meta, _, path = rec.partition(b"\t")
        m = meta.split()
        path = path.decode("utf-8", "replace")
        if (
            m[1] == b"blob"
            and m[3] != b"-"
            and int(m[3]) <= cg.MAX_BYTES
            and cg.counts(path)
            and not extra_skip(path)
        ):
            files[path] = m[2].decode()
    out = git(repo, "cat-file", "--batch", data="".join(b + "\n" for b in set(files.values())).encode())
    size, i = {}, 0
    while i < len(out):
        nl = out.index(b"\n", i)
        oid, _kind, n = out[i:nl].split()
        body = out[nl + 1 : nl + 1 + int(n)]
        size[oid.decode()] = (lines(body), generated(body))
        i = nl + int(n) + 2
    return {p: size[b][0] for p, b in files.items() if not size[b][1]}


def top_dir(old, new):
    """Walk down from the root into the child directory that grew most, while
    that child holds at least 60% of its parent's growth; at most 3 levels."""
    prefix, best = "", None
    for _ in range(3):
        grow = {}
        for side, sign in ((new, 1), (old, -1)):
            for p, n in side.items():
                if not p.startswith(prefix):
                    continue
                rest = p[len(prefix) :].split("/")
                if len(rest) > 1:
                    grow[rest[0]] = grow.get(rest[0], 0) + sign * n
        if not grow:
            break
        name, g = max(grow.items(), key=lambda kv: kv[1])
        parent = sum(n for p, n in new.items() if p.startswith(prefix)) - sum(
            n for p, n in old.items() if p.startswith(prefix)
        )
        if g <= 0 or (best and g < 0.6 * parent):
            break
        prefix, best = prefix + name + "/", (prefix + name + "/", g)
    return best


def measure(cg, url, since):
    with tempfile.TemporaryDirectory() as work:
        hist = os.path.join(work, "hist.git")
        # Commits only (no trees, no blobs) to find the commit a year ago.
        subprocess.run(
            ["git", "clone", "-q", "--bare", "--single-branch", "--filter=tree:0", url, hist],
            check=True,
        )
        head = git(hist, "symbolic-ref", "HEAD").decode().strip()
        now_sha = git(hist, "rev-parse", head).decode().strip()
        old_sha = git(hist, "rev-list", "-1", "--first-parent", f"--before={since}", head)
        old_sha = old_sha.decode().strip()
        snap = os.path.join(work, "snap.git")
        git(work, "init", "-q", "--bare", snap)
        git(snap, "fetch", "-q", "--depth=1", "--no-tags", url, *filter(None, [old_sha, now_sha]))
        new = tree(cg, snap, now_sha)
        old = tree(cg, snap, old_sha) if old_sha else {}
    a, b = sum(old.values()), sum(new.values())
    top = top_dir(old, new)
    return {
        "repo": url.removeprefix("https://github.com/"),
        "url": url,
        "old_commit": old_sha[:12],
        "new_commit": now_sha[:12],
        "lines_then": a if old_sha else None,
        "lines_now": b,
        "growth_pct": round((b - a) * 100 / a, 1) if a else None,
        "top_dir": top[0] if top else None,
        "top_dir_growth": top[1] if top else None,
    }


def main(script, repos_file, out_path):
    cg = load(script)
    today = date.today()
    since = (today - timedelta(days=365)).isoformat()
    urls = [u.split("#")[0].strip() for u in open(repos_file)]
    rows = []
    for url in filter(None, urls):
        print("counting", url, flush=True)
        rows.append(measure(cg, url, since))
        print("  ", rows[-1], flush=True)
    rows.sort(key=lambda r: (r["growth_pct"] is None, -(r["growth_pct"] or 0)))
    for r in rows:  # same groups as the report's chart
        r["group"] = "AI tool" if r["repo"].split("/")[1] in cg.AI else "control"
    data = {"updated": today.isoformat(), "since": since, "repos": rows}
    with open(out_path, "w") as f:
        json.dump(data, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main(*sys.argv[1:4])

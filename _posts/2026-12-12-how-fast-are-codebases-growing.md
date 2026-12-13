---
comments: true
author: krishan
layout: post
categories: agents
date: 2026-12-12 18:00:00 -0800
title: "How fast are codebases growing? 24 repos, 2023 to 2026"
description: "Source lines in 24 open-source repos on five dates, 2023 to 2026: twelve AI tools and twelve mature projects as a control group. Plus this week's recount."
permalink: /bloat-index/
---

I counted source lines in 24 open-source repos on five dates: 2023-01-01,
2024-01-01, 2025-01-01, 2026-01-01 and 2026-11-20. Twelve are AI tools
(coding-agent CLIs, LLM frameworks, model runners), a group where heavy
agent-assisted development is common. Twelve are mature projects used as a
control group (web frameworks, databases, CLI tools, a runtime).

The question: have codebases been growing faster since coding agents became
common?

**Try it on your repo.** Clone it, then run
[`ratchet growth`](https://github.com/krishansubudhi/ratchet#free-growth-report) in the checkout:

```sh
pip install ratchet-size
ratchet growth path/to/repo --days 365
```

It prints the size then and now, a weekly table and the files that grew
most. It counts the way `ratchet check` does (non-blank lines, or tokens),
so its numbers will not match the table below exactly.

![Source lines indexed to 2025-01-01 = 100](/assets/bloat-index/code-growth.svg){: width="760" height="420" }

## Results

"-" means the repo had no commit before that date. Growth columns compare
two dates; 2025-01→today spans about 23 months.

| Group | Repo | 2023-01 | 2024-01 | 2025-01 | 2026-01 | Today | 2023→24 | 2024→25 | 2025→26 | 2025-01→today |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| AI tool | [Aider-AI/aider](https://github.com/Aider-AI/aider) | - | 10,773 | 25,622 | 38,339 | 38,495 | n/a | +138% | +50% | +50% |
| AI tool | [BerriAI/litellm](https://github.com/BerriAI/litellm) | - | 53,712 | 293,512 | 953,007 | 4,673,304 | n/a | +446% | +225% | +1492% |
| AI tool | [cline/cline](https://github.com/cline/cline) | - | - | 21,538 | 210,513 | 721,167 | n/a | n/a | +877% | +3248% |
| AI tool | [continuedev/continue](https://github.com/continuedev/continue) | - | 45,785 | 97,007 | 318,555 | 321,366 | n/a | +112% | +228% | +231% |
| AI tool | [crewAIInc/crewAI](https://github.com/crewAIInc/crewAI) | - | 1,310 | 26,132 | 154,615 | 414,405 | n/a | +1895% | +492% | +1486% |
| AI tool | [google-gemini/gemini-cli](https://github.com/google-gemini/gemini-cli) | - | - | - | 330,577 | 761,311 | n/a | n/a | n/a | n/a |
| AI tool | [langchain-ai/langchain](https://github.com/langchain-ai/langchain) | 12,388 | 328,012 | 563,775 | 316,091 | 433,978 | +2548% | +72% | -44% | -23% |
| AI tool | [ollama/ollama](https://github.com/ollama/ollama) | - | 13,225 | 141,997 | 299,345 | 434,859 | n/a | +974% | +111% | +206% |
| AI tool | [open-webui/open-webui](https://github.com/open-webui/open-webui) | - | 12,464 | 103,890 | 178,343 | 373,988 | n/a | +734% | +72% | +260% |
| AI tool | [openai/codex](https://github.com/openai/codex) | - | - | - | 270,393 | 2,503,141 | n/a | n/a | n/a | n/a |
| AI tool | [sst/opencode](https://github.com/sst/opencode) | - | - | - | 122,507 | 1,382,738 | n/a | n/a | n/a | n/a |
| AI tool | [vercel/ai](https://github.com/vercel/ai) | - | 9,566 | 81,493 | 289,903 | 1,042,623 | n/a | +752% | +256% | +1179% |
| control | [astral-sh/ruff](https://github.com/astral-sh/ruff) | 53,637 | 237,555 | 366,721 | 553,886 | 856,356 | +343% | +54% | +51% | +134% |
| control | [BurntSushi/ripgrep](https://github.com/BurntSushi/ripgrep) | 41,398 | 50,148 | 50,337 | 52,358 | 56,247 | +21% | +0% | +4% | +12% |
| control | [django/django](https://github.com/django/django) | 457,904 | 469,781 | 490,485 | 514,590 | 539,667 | +3% | +4% | +5% | +10% |
| control | [expressjs/express](https://github.com/expressjs/express) | 16,875 | 16,875 | 19,004 | 19,119 | 19,912 | +0% | +13% | +1% | +5% |
| control | [fastapi/fastapi](https://github.com/fastapi/fastapi) | 58,444 | 108,364 | 112,562 | 105,272 | 136,253 | +85% | +4% | -6% | +21% |
| control | [gin-gonic/gin](https://github.com/gin-gonic/gin) | 17,890 | 18,191 | 19,868 | 22,346 | 24,258 | +2% | +9% | +12% | +22% |
| control | [junegunn/fzf](https://github.com/junegunn/fzf) | 20,513 | 23,085 | 27,846 | 34,730 | 45,113 | +13% | +21% | +25% | +62% |
| control | [pallets/flask](https://github.com/pallets/flask) | 17,293 | 16,530 | 16,987 | 17,375 | 17,530 | -4% | +3% | +2% | +3% |
| control | [psf/requests](https://github.com/psf/requests) | 10,259 | 10,276 | 10,734 | 10,776 | 11,561 | +0% | +4% | +0% | +8% |
| control | [redis/redis](https://github.com/redis/redis) | 152,417 | 150,077 | 162,023 | 192,432 | 246,423 | -2% | +8% | +19% | +52% |
| control | [sqlite/sqlite](https://github.com/sqlite/sqlite) | 436,897 | 461,000 | 460,621 | 441,424 | 472,159 | +6% | -0% | -4% | +3% |
| control | [tokio-rs/tokio](https://github.com/tokio-rs/tokio) | 122,540 | 145,898 | 156,803 | 166,364 | 189,301 | +19% | +7% | +6% | +21% |

Medians across each group (from the same data):

| Period | AI tools | Control |
|---|--:|--:|
| 2023-01 → 2024-01 | +2548% (1 repo) | +4.1% |
| 2024-01 → 2025-01 | +590.0% (8 repos) | +6.0% |
| 2025-01 → 2026-01 | +224.7% (9 repos) | +4.5% |
| 2026-01 → 2026-11-20 | +149.2% (12 repos) | +8.0% |
| 2025-01 → 2026-11-20 | +260.0% (9 repos) | +16.2% |

## Findings

1. **The mature projects are growing faster this year than in any earlier
   year measured.** The control group's median growth was 4.1%, 6.0% and
   4.5% in 2023, 2024 and 2025. In the first 10.6 months of 2026 it was
   8.0%. 9 of the 12 control repos grew more in 2026 so far than in all of
   2025 (the exceptions: django, gin, flask). redis went from +19% to +28%,
   fastapi from -6% to +29%, requests from +0.4% to +7%.
2. **AI tool repos are huge and still growing fast.** openai/codex went from
   270,393 to 2,503,141 lines in 2026 alone (more than 9x). sst/opencode went from
   122,507 to 1,382,738. cline went from 21,538 lines at the start of 2025
   to 721,167 today. gemini-cli did not exist at the start of 2025 and has
   761,311 lines now. The codex and litellm jumps looked like generated or
   bundled files getting through the filter. They are not; see
   [the audit below](#litellm-and-codex-audited). Leaving out generated and
   data files, codex grew 9.3x in 2026 and litellm 4.9x.
3. **Young projects always grow fast, so the AI group is not a clean
   comparison.** Most AI tool repos started in 2023 or 2024; triple-digit
   percentages on a small base are what young projects do. The more telling
   signal is that their growth did not slow as they got big: vercel/ai grew
   +256% in 2025 from 81,493 lines, then from 289,903 to 1,042,623 in 2026.
4. **Not everything grows.** flask (17,293 → 17,530), sqlite (436,897 →
   472,159) and express (16,875 → 19,912) barely moved over almost four
   years. langchain shrank 44% in 2025, most likely because integrations
   were moved out into separate packages.

So the hypothesis is partly supported: in the control group, median growth
rose to 8.0% in 2026 so far, from 4.1% to 6.0% a year in 2023 to 2025. Whether coding agents caused that
is not something this data can show.

## litellm and codex, audited

These two rows grew the most in 2026: litellm from 953,007 to 4,673,304
lines, codex from 270,393 to 2,503,141. I wanted to rule out generated or
bundled files getting through the filter (a built web UI, protobuf output,
vendored crates), so I counted again at the same commits, file by file,
with the script in the method section. Its totals match the table exactly.

Neither count includes vendored code, lock files or bundled JavaScript. The
filter already drops `vendor/`, `Cargo.lock` and litellm's built UI (it sits
under an `out/` directory), and the model price list is JSON, which is not
counted. What does get through is small:

| | litellm | codex |
|---|--:|--:|
| Counted, 2026-01 | 953,007 | 270,393 |
| Counted, today | 4,673,304 | 2,503,141 |
| Generated files in today's count (header says generated) | 5,296 | 10,030 |
| Data written as code, not in the row above | 42,873 | 810 |
| **Hand-written, 2026-01** | **952,835** | **268,106** |
| **Hand-written, today** | **4,625,135** | **2,492,301** |
| Growth, counted | 4.90x | 9.26x |
| Growth, hand-written | 4.85x | 9.30x |
| Share of 2026 growth that is generated or data | 1.3% | 0.4% |

Most of the generated lines are, in litellm, two prompt lists in the
dashboard's `src/data/`; in codex, the
TypeScript schema in `codex-rs/app-server-protocol/schema/`, OpenAPI models
and protobuf output. The data files are litellm's cost-tracking test cases
(`tests/integration/cost_calculation/cases/`, 40,217 lines of Python
literals moved there from a JSON file), the rest of the dashboard's
`src/data/`, and the rest of codex's schema directory. Over the longer
span, hand-written litellm went from 293,512 lines at 2025-01 (nothing
excluded) to 4,625,135 today: +1476%, against +1492% in the table.

The [weekly numbers](#this-weeks-numbers) at the end of this post use the
same counting script over a rolling year (2025-12-13 to 2026-12-13 as of
writing), which is why their litellm and codex figures differ from the ones
here; they also leave out generated headers and translation tables.

So the suspicion was wrong, and the table's figures stand. Where the
growth went:

| Repo | Directory | 2026-01 | Today | Growth |
|---|---|--:|--:|--:|
| litellm | `tests/` | 405,409 | 2,639,008 | +2,233,599 |
| litellm | dashboard UI (`ui/`, moved to `litellm/ui/`) | 120,890 | 521,950 | +401,060 |
| litellm | `litellm/rust/` (new Rust crates) | 0 | 342,957 | +342,957 |
| codex | `codex-rs/tui/` | 47,109 | 543,162 | +496,053 |
| codex | `codex-rs/core/` | 85,903 | 549,971 | +464,068 |
| codex | `codex-rs/app-server/` | 14,176 | 225,556 | +211,380 |

Tests are a large part of both. 60% of litellm's 2026 growth is under
`tests/`. In codex, files under a `tests/` directory or named `*_tests.rs`,
`tests.rs` or `*.test.ts` went from 58,946 to 1,230,935 lines, about half
of today's count. The same figures are in
[`code-growth-audit.csv`](https://github.com/krishansubudhi/ratchet/blob/main/docs/code-growth-audit.csv).

## Method

The numbers in this report came from a one-off script, kept at the commit that made them:
[`scripts/code_growth.py@94f2a9b`](https://github.com/krishansubudhi/ratchet/blob/94f2a9b/scripts/code_growth.py),
stdlib and git only. For each repo it makes a bare clone of the default branch
and takes `git rev-list -1 --first-parent --before=<date>` for each date. It
counts newlines in every file that:

- has a code extension (`.py .js .ts .tsx .go .rs .c .h .cpp .java .kt .rb
  .php .cs .swift .sh .vue .svelte .sql .css` and others; full list in the
  script);
- is not under a directory named `vendor`, `third_party`, `node_modules`,
  `dist`, `build`, `target`, `generated`, `docs`, `examples`, `fixtures`,
  `testdata`, `snapshots` or similar;
- is not a lock file, a minified file, or a file with `generated` or `.pb.`
  in its name;
- is 512 KB or smaller and not binary.

Blank lines, comments and tests all count. Raw output for every repo and
date, with commit hashes, is in [`code-growth-data.csv`](https://github.com/krishansubudhi/ratchet/blob/main/docs/code-growth-data.csv).
To rerun it or redraw the chart, use the script at that commit
(`--svg docs/code-growth-data.csv` draws the chart).

The litellm and codex audit fetched only the commits in the CSV, one at a
time, and ran the script below next to `code_growth.py` from 94f2a9b. It
uses the same filter, then marks a file as generated if one of its first 10
lines says so (`@generated`, `do not edit`, `auto-generated`, a line that
starts `Generated by` or `Generated from`, `this file is generated`). Data files are named by path on the command line.

```sh
git init -q --bare litellm.git
for sha in c339a3a619889ac1ae39a891fb8f5bd5bbd9d410 5669abf8240d33a1176cd50efb144c40e720e3ec; do
  git -C litellm.git fetch -q --depth=1 https://github.com/BerriAI/litellm $sha
done
python growth_audit.py litellm.git c339a3a61988 5669abf8240d \
  'litellm-dashboard/src/data/' 'cost_calculation/cases/'

git init -q --bare codex.git
for sha in 66b7c673e96d61c4d767086c0ed438a4b163d357 66618f0512ccd43ebd9784f3f0af3f9e93ca6d0c; do
  git -C codex.git fetch -q --depth=1 https://github.com/openai/codex $sha
done
python growth_audit.py codex.git 66b7c673e96d 66618f0512cc \
  'app-server-protocol/schema/' 'codex-backend-openapi-models/'
```

The litellm 2025-01 figure comes from the same run with start commit
`38bfefa6ef5568d48b87ce6a2e70d1d01477672e`. The dashboard row adds the old
top-level `ui/` (120,890 lines at 2026-01) to the depth-2 `litellm/ui` line.
The test-file total for codex is the sum of lines over paths matching
`/tests?/|_tests?\.rs$|/tests\.rs$|\.test\.ts$`.

<details markdown="1"><summary><code>growth_audit.py</code></summary>

```python
"""Where did a repo's lines go? Same filter as code_growth.py@94f2a9b.

python growth_audit.py GIT_DIR START_SHA END_SHA [DATA_PATH_REGEX ...]
"""

import re
import subprocess
import sys
from collections import Counter

sys.path.insert(0, ".")  # code_growth.py from 94f2a9b, saved next to this file
from code_growth import MAX_BYTES, counts

MARK = re.compile(
    r"@generated|do not edit|auto-?generated|automatically generated"
    r"|^\W*generated (by|from)\b|\b(file|code) (is |was )?(auto-?)?generated\b",
    re.I,
)


def files(repo, sha):
    """{path: (lines, one of its first 10 lines says it is generated)} per counted file."""
    git = ["git", "-C", repo]
    tree = subprocess.run([*git, "ls-tree", "-r", "-l", "-z", sha], capture_output=True).stdout
    keep = {}
    for entry in filter(None, tree.split(b"\0")):
        meta, _, path = entry.partition(b"\t")
        _, kind, oid, size = meta.split()
        path = path.decode("utf-8", "replace")
        if kind == b"blob" and size != b"-" and int(size) <= MAX_BYTES and counts(path):
            keep[path] = oid.decode()
    out = subprocess.run(
        [*git, "cat-file", "--batch"], input="\n".join(keep.values()).encode() + b"\n",
        capture_output=True,
    ).stdout
    blobs, i = {}, 0
    while i < len(out):
        nl = out.index(b"\n", i)
        oid, _, size = out[i:nl].split()
        body = out[nl + 1 : nl + 1 + int(size)]
        n = 0 if b"\0" in body[:8000] else body.count(b"\n") + (not body.endswith(b"\n") and bool(body))
        head = body.decode("utf-8", "replace").splitlines()[:10]
        blobs[oid.decode()] = (n, any(MARK.search(line) for line in head))
        i = nl + int(size) + 2
    return {p: blobs[o] for p, o in keep.items()}


def report(repo, start, end, *data):
    for sha in (start, end):
        f = files(repo, sha)
        excl = {p: n for p, (n, gen) in f.items() if gen or any(re.search(r, p) for r in data)}
        total = sum(n for n, _ in f.values())
        print(f"{sha[:12]} counted {total:,} generated/data {sum(excl.values()):,} "
              f"hand-written {total - sum(excl.values()):,}")
    for depth in (1, 2):
        s, e = (Counter(), Counter())
        for c, sha in ((s, start), (e, end)):
            for p, (n, _) in files(repo, sha).items():
                c["/".join(p.split("/")[:depth])] += n
        print(f"top growth at depth {depth}:")
        for d in sorted(set(s) | set(e), key=lambda d: s[d] - e[d])[:5]:
            print(f"  {d:40} {s[d]:>10,} -> {e[d]:>10,} ({e[d] - s[d]:+,})")


if __name__ == "__main__":
    report(*sys.argv[1:])
```

</details>

## Limits

- Line counts are not quality, effort or value. More lines can mean more
  features, more tests, or more mess.
- Growth has many causes: funding, team size, popularity, monorepo moves,
  code moved in or out of a repo. langchain's drop and litellm's size
  (2,639,008 of its 4,673,304 lines sit under `tests/`) are examples.
- 24 repos picked by hand is a small sample, not a survey. Picking repos
  that are well known today biases toward projects that grew.
- The groups are not "written by agents" versus "written by people". I do
  not know how much of any repo was written with an agent.
- No claim of causation. The 2026 rise in the control group fits the
  hypothesis, but one year of faster growth in 12 repos is a hint, not proof.

{% include bloat-index-weekly.md %}

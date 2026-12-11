---
comments: true
author: krishan
layout: post
categories: agents
date: 2026-12-10 18:00:00 -0800
title: "My size-budget check passed for ten days. It couldn't fail."
description: "My GitHub Action's v0 tag stayed on an old version that counted lines against a ceiling meant for tokens. It printed ok for ten days. Here is why my own CI never noticed, and the fix."
---

Ratchet is a small tool I maintain. It gives a repo a code-size budget that can only go down, so a coding agent can't quietly double the codebase. You run it as a CLI, a pre-commit hook, or a GitHub Action. The Action is the one most people copy, and the docs tell them to pin it like this:

```yaml
- uses: krishansubudhi/ratchet@v0
```

In 0.3.0 I added token counting. Lines are easy to game (one long line instead of ten short ones), so the config got a `"unit": "tokens"` key and the ceilings moved from line numbers to token numbers. On ratchet's own repo the source ceiling went from about a thousand lines to 12,588 tokens. I released 0.3.0 on November 30. Tests passed, PyPI had it, the repo's own CI was green.

The release workflow did one thing: build the package and publish it to PyPI. Creating the GitHub release and moving the `v0` tag were manual steps. The last time I moved `v0` was at 0.2.2, and 0.3.0 never got a GitHub release at all. So anyone using the Action with `@v0` was still running 0.2.2.

0.2.2 doesn't know what `"unit"` means. It ignores the key, counts lines, and compares them to the ceiling. On my repo that check printed:

```
ratchet: ok -- source 1,279/12,588, tests 424/5,162
```

1,279 lines against a 12,588 ceiling that was meant for tokens. To fail, the code would have had to grow almost tenfold. It even suggested I run `ratchet tighten` to bank the shrinkage. Green every time, for ten days.

![Two bars against a ceiling of 12,588. The 0.2.2 bar is short: 1,279 lines read as if they were tokens. The 0.3.0 bar on the same code reaches 12,576 tokens, just under the ceiling.](/assets/size-budget-check-couldnt-fail/before-after.svg)

I didn't catch it because I dogfood ratchet in its own CI with `uses: ./`, which runs the code in the checkout. That's the newest code, so it worked. Users don't run `./`. They run whatever `v0` points at. I was testing a path nobody else uses.

![Two paths. My own CI uses the checked-out code, version 0.3.0, which counts tokens: 12,576 out of 12,588. Users' workflows use the v0 tag, which never moved off 0.2.2 and counts lines: 1,279 out of 12,588. Both printed ok.](/assets/size-budget-check-couldnt-fail/two-paths.svg)

The fix was [PR #17](https://github.com/krishansubudhi/ratchet/pull/17). The release workflow now has a third job that runs after the PyPI publish: it creates the GitHub release from the tag and force-moves the major tag (`v0`) to that commit. Then I moved `v0` to 0.3.0 by hand, one last time. The same tree now reads `source 12,576/12,588`, which is what it should say: close to the ceiling, but under.

What I took from it:

A guard that always passes looks exactly like a healthy guard. Nobody files an issue about a check that's green. Red gets attention. Green just gets merged.

Test the guard the way users consume it. For a GitHub Action that means the pinned tag, not the checkout. Next I want a CI job that runs `@v0` against a fixture that should be refused, and fails if it isn't.

Any step that lives in someone's head will get skipped. Mine was skipped at 0.2.3 too. 0.2.3 got a GitHub release, but `v0` stayed where it was, and nothing complained because that release only changed `ratchet init`.

The repo: [github.com/krishansubudhi/ratchet](https://github.com/krishansubudhi/ratchet)

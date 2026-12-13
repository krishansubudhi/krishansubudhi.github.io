---
title: Bloat Index
icon: fas fa-chart-line
order: 5
description: Well-known open-source repos ranked by how fast their source code grew over the last year. Recounted every week.
---

{% assign d = site.data.bloat_index %}

Which well-known open-source projects are growing fastest? This table counts
source lines in each repo today and one year ago, and ranks them by growth.
It is recounted every week.

**Last updated: {{ d.updated }}** (compared with the last commit before {{ d.since }}).

| # | Repo | Lines a year ago | Lines now | Growth | Directory that grew most |
|--:|---|--:|--:|--:|---|
{% for r in d.repos %}| {{ forloop.index }} | [{{ r.repo }}]({{ r.url }}) | {% if r.lines_then %}{{ r.lines_then | intcomma }}{% else %}-{% endif %} | {{ r.lines_now | intcomma }} | {% if r.growth_pct %}{% if r.growth_pct > 0 %}+{% endif %}{{ r.growth_pct | round: 1 }}%{% else %}new{% endif %} | {% if r.top_dir %}`{{ r.top_dir }}` (+{{ r.top_dir_growth | intcomma }}){% else %}-{% endif %} |
{% endfor %}
{% if d.repos.size == 0 %}
_Not counted yet._
{% endif %}
{% if d.note %}
_{{ d.note }}_
{% endif %}

## How it is counted

Every week a scheduled job makes a fresh clone of each repo's default branch
and counts lines at two commits: the latest one, and the last one before the
date a year ago.

- **Counted:** files with a code extension (Python, JavaScript, TypeScript,
  Go, Rust, C and C++, Java, and so on). Blank lines, comments and tests all
  count.
- **Not counted:** directories such as `vendor`, `third_party`,
  `node_modules`, `dist`, `build`, `generated`, `docs`, `examples` and
  `fixtures`; lock files, minified files, generated files; anything over
  512 KB or binary.
- **Directory that grew most:** the top-level directory with the largest
  line growth, followed down while one subdirectory holds most of that
  growth.

The exact rules are in
[the counting script](https://github.com/krishansubudhi/ratchet/blob/94f2a9b/scripts/code_growth.py).
A line count says nothing about quality. More lines can be new features, new
tests, or code moved in from another repo.

Spotted a wrong number or a file that should not count?
[Open an issue on ratchet](https://github.com/krishansubudhi/ratchet/issues/new).

If you want your own repo to stop growing without anyone deciding to let it,
[ratchet](https://github.com/krishansubudhi/ratchet) is a size budget that
can only go down.

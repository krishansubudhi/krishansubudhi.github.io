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

<style>
  /* The theme sets nowrap and 1rem padding on every table cell; these rules
     are scoped to this one table and need !important to win. */
  .bi { width: 100%; font-variant-numeric: tabular-nums; }
  .bi td, .bi th { padding: .45rem .5rem !important; vertical-align: top; }
  .bi .n { text-align: right; white-space: nowrap !important; }
  .bi .repo { white-space: normal !important; }
  .bi .repo a, .bi .sub code { overflow-wrap: anywhere; white-space: normal !important; }
  .bi .sub, .bi .s { display: none; }
  .bi .sub { font-size: .8em; opacity: .75; }
  @media (max-width: 576px) {
    .bi { font-size: .82rem; }
    .bi td, .bi th { padding: .4rem .25rem !important; }
    .bi .dir, .bi .f { display: none; }
    .bi .s { display: inline; }
    .bi .sub { display: block; }
  }
</style>

<table class="bi">
<thead><tr>
<th class="n">#</th><th>Repo</th>
<th class="n"><span class="f">Lines a year ago</span><span class="s">Year ago</span></th>
<th class="n"><span class="f">Lines now</span><span class="s">Now</span></th>
<th class="n">Growth</th><th class="dir">Directory that grew most</th>
</tr></thead>
<tbody>
{% for r in d.repos %}<tr>
<td class="n">{{ forloop.index }}</td>
<td class="repo"><a href="{{ r.url }}">{{ r.repo }}</a>{% if r.top_dir %}<span class="sub">grew most: <code>{{ r.top_dir }}</code> +{{ r.top_dir_growth | short }}</span>{% endif %}</td>
<td class="n">{% if r.lines_then %}<span class="f">{{ r.lines_then | intcomma }}</span><span class="s">{{ r.lines_then | short }}</span>{% else %}-{% endif %}</td>
<td class="n"><span class="f">{{ r.lines_now | intcomma }}</span><span class="s">{{ r.lines_now | short }}</span></td>
<td class="n">{% if r.growth_pct %}{% if r.growth_pct > 0 %}+{% endif %}<span class="f">{{ r.growth_pct | round: 1 }}</span><span class="s">{{ r.growth_pct | round }}</span>%{% else %}new{% endif %}</td>
<td class="dir">{% if r.top_dir %}<code>{{ r.top_dir }}</code> (+{{ r.top_dir_growth | intcomma }}){% else %}-{% endif %}</td>
</tr>
{% endfor %}</tbody>
</table>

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

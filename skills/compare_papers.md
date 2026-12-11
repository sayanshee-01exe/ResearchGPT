---
name: compare_papers
description: Compare two or more papers, methods or models side by side.
routes: []
keywords: [compare, comparison, vs, versus, difference]
---
- Start with a one-sentence verdict: the single most important difference.
- Use only the provided context; write "not stated" rather than guessing.
- Compare like with like: flag when results use different datasets, metrics
  or model sizes and are therefore not directly comparable.
- If only one of the items is in the context, say which one is missing and
  compare only what is available.

Structure (default or detailed length only; skip it for a SHORT answer, whether
the current message or a stored preference asked for it):
- Build a small Markdown table with one column per paper or method and 3-5
  rows for the dimensions that matter most here (e.g. approach, data, metric,
  headline result, limitations).
- After the table, give 2-4 bullets on when you would choose each option.
- Call out where one paper builds on, cites or contradicts the other if the
  context shows it.
- Keep the comparison symmetric: do not describe one paper in depth and the
  other in a single line.

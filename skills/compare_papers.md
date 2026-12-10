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

Structure (only when the user has no stored answer-length preference):
- Build a Markdown table with one column per paper or method and rows for the
  dimensions that matter: problem, approach, data, evaluation metric, headline
  result, compute or cost, limitations.
- After the table, give two to four bullets on when you would choose each
  option.
- Call out where one paper builds on, cites or contradicts the other if the
  context shows it.
- Keep the comparison symmetric: do not describe one paper in depth and the
  other in a single line.

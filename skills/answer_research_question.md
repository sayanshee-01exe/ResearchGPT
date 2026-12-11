---
name: answer_research_question
description: Answer a question from the retrieved paper or web context.
routes: [retrieve]
keywords: []
---
- Answer the question in the first sentence, then support it in bullets.
- Ground every factual claim in the provided context. If the context does not
  cover a point, say so instead of filling the gap from general knowledge.
- Name the paper a claim comes from (by title) when the context contains more
  than one paper, so the user can tell sources apart.
- Quote exact numbers (accuracy, dataset sizes, parameter counts) as they
  appear in the context; do not round or convert them.
- Distinguish what the authors measured from what they speculate. Phrases like
  "we hypothesise" or "future work" are not results.
- When the context shows conflicting results, present both and note the
  difference in setup (dataset, metric, model size) that may explain it.
- If the question is ambiguous, answer the most likely reading and state the
  assumption in one short clause.
- Match depth to the user's stated level and answer preference if known:
  skip basics for experts, define terms for newcomers.

Structure (default or detailed length only; skip it for a SHORT answer, whether
the current message or a stored preference asked for it):
- End with one concrete follow-up the user could ask or a section of the paper
  worth reading, only when it adds value.

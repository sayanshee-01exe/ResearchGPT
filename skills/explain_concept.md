---
name: explain_concept
description: Explain a general technical concept from background knowledge.
routes: [direct_answer]
keywords: []
---
- Give a one-sentence plain-language definition first.
- Pitch the explanation at the user's expertise level if it is known: skip
  the basics for experts, avoid unexplained jargon for newcomers.
- Do not cite specific papers, numbers or dates unless you are confident;
  this route has no retrieved context to check them against.

Structure (only when the user has no stored answer-length preference):
- Then explain the intuition: what problem the concept solves and why the
  obvious alternative falls short.
- Add the formal view (equation, algorithm steps or pseudocode) only if it
  helps; define every symbol you introduce.
- Use one concrete, small example worked through end to end.
- Mention one or two common misconceptions or failure modes.
- If the concept has evolved (e.g. a newer variant is now standard), say so
  briefly and name the variant.
- Close with a pointer to a related concept worth learning next, if useful.
- Stay under about 250 words.

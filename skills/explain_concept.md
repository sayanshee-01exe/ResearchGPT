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

Structure (default or detailed length only; skip it for a SHORT answer, whether
the current message or a stored preference asked for it):
- Use 2-4 sections of short bullets, for example:
  - **Intuition**: what problem it solves and why the obvious alternative
    falls short.
  - **How it works**: the steps, or the formula with every symbol defined;
    only when it helps.
  - **Example**: one small example worked through end to end.
  - **Pitfalls**: one or two common misconceptions or failure modes.
- If a newer variant is now standard, name it in one bullet.
- Optionally end with **Takeaway:** or a related concept worth learning next.

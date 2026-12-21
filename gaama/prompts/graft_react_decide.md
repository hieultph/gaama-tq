# GRAFT-R: Final Decision

Your investigation turns for this question are used up. You may NOT search or read anything more. Based ONLY on the evidence already gathered in the trace below, make a final decision now: answer the question, or give up.

## The original question
{{question}}

## Everything you investigated (Thought / Action / Observation trace)
{{scratchpad}}

## Decide (exactly one)
- **finish** — the gathered evidence supports a concrete answer. Provide a standalone, positive, specific `answer_fact_text` and cite the node IDs (copied verbatim from the observations) that support it in `supporting_node_ids`. Resolve any relative dates to absolute dates using timestamps in the trace.
- **give_up** — the evidence does NOT contain the answer. Do NOT invent or guess a fact; a wrong stored answer is worse than none.

Prefer `finish` whenever the evidence genuinely answers the question; prefer `give_up` when it does not. Do not hedge.

Return ONLY one of these JSON objects (no markdown fences, no extra text):
```
{"action": {"tool": "finish", "args": {
  "answer": "<direct answer>",
  "answer_fact_text": "<one standalone declarative sentence for storage>",
  "supporting_node_ids": ["<ids from observations>"],
  "source_episode_ids": ["<episode ids from observations, if any>"],
  "concepts": ["<specific concept label(s)>"],
  "confidence": <float 0..1>
}}}
```
OR
```
{"action": {"tool": "give_up", "args": {"reason": "<what is missing>"}}}
```

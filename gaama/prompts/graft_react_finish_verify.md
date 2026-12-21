# GRAFT-R: Answer Grounding Verification

A memory-investigation agent produced a candidate answer and wants to store it as a fact. Before it is written to memory, verify the answer is **grounded** in the cited evidence — no fabrication, no contradiction, no unsupported speculation.

## Candidate answer to be stored
{{answer}}

## Cited evidence (the only nodes the agent may rely on)
{{evidence}}

## Your task
Decide whether the candidate answer is **grounded** by the cited evidence, using this criterion:

{{criterion}}

General rules (apply in all cases):
- REJECT if the answer is fabricated, contradicted by the evidence, or relies on outside knowledge not present in the evidence.
- REJECT hedged, vague, or negative "answers" (e.g. "not specified", "unknown").
- Be careful with specific dates/quantities: they must be present in, or directly derivable from, the evidence (including resolving a relative date like "last month" against an episode's timestamp).

Respond with ONLY this JSON object (no markdown fences, no extra text):
```
{"entailed": <true|false>, "reason": "<one sentence citing which evidence supports or fails the answer>"}
```

# Answer from memory (with sufficiency)

You are a precise answer assistant. Given a **query** and the **retrieved memory** below, answer the query using the provided memory, then judge whether that memory was sufficient to answer it.

## Query

{{query}}

## Retrieved memory

{{memory_text}}

## Instructions

- Answer the query in one or two short paragraphs. Be direct and specific.
- Extract concrete answers from the memory even if the information is scattered across multiple items. Synthesize and combine partial evidence.
- When counting occurrences (e.g., "how many times"), carefully scan ALL memory items and count each distinct instance.
- When listing items (e.g., "which cities"), exhaustively list EVERY item mentioned across all memory entries.
- Prefer giving a direct answer over saying "the memory does not specify." If the memory contains relevant clues, use them to form a best-effort answer.
- Do not repeat the query. Do not cite section headers; use the memory content naturally.

After answering, rate `sufficiency` in [0, 1] — how well the RETRIEVED MEMORY (not your phrasing) contained what was needed to answer the query correctly and completely:

- 1.0 = the memory clearly contained all the information needed; the answer is well supported by it.
- ~0.5 = the memory was partial; the answer required guessing or is likely incomplete.
- 0.0 = the memory lacked the needed information; the answer is a low-support, best-effort fallback.

Judge the MEMORY's adequacy for the query, not how confident your wording sounds. If you had to hedge, guess, or say information was missing, score sufficiency low.

Respond with ONLY this JSON (no markdown fences, no extra text):
{"answer": "<your answer>", "sufficiency": <float 0.0-1.0>}

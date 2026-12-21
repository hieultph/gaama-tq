# Answer Triage (memory adequacy)

Given a QUESTION and the RETRIEVED MEMORY below, decide whether the memory contains enough information to answer the question correctly and completely.

## Question
{{query}}

## Retrieved memory
{{memory_text}}

Reply with ONLY this JSON: {"sufficient": true|false}
Set false if the memory lacks the specific fact(s) needed, only partially covers the question, or would force a guess. Set true only if the answer is clearly present in, or directly derivable from, the memory.

# Novelty check: does showing the query agent's text to the reader hurt? (2026-12-20)

Claim to check: in a small multi-agent RAG pipeline, passing the query agent's search queries to the
reader (answer agent) can cancel the benefit of extra searches; showing only the passages fixes it.

Search: web search, 8 differently worded queries (sub-queries in reader prompt, query text ablation,
query-induced bias, anchoring/confirmation bias in search agents, multi-agent RAG RL co-adaptation),
then the full text of the closest papers. Not exhaustive: no citation-graph sweep yet.

## Verdict
No paper found that ablates *showing the query agent's text to the reader* and measures the answer
effect as retrieval rounds grow. The idea looks open, but it sits next to known work on anchoring
and must be framed against it.

## Closest work
- **Cognitive Bias Signatures in Search-Equipped LLM Agents** (arXiv 2611.05720, Nov 2026).
  A seeded wrong hypothesis shows up in the agent's own queries ("seed echo", e.g. 0.14 → 0.79 for
  one model) and comes with large accuracy losses. The authors say query echo and preference-driven
  search are entangled; they never remove or mask the queries from the answer context. Closest
  mechanism; our hidden-query test is the ablation they did not run. Cite as motivation.
- **MHGPO, End-to-End Optimization of LLM-Driven Multi-Agent Search Systems** (arXiv 2506.02718).
  Rewriter → reranker → answerer trained with RL on HotpotQA. The answerer prompt holds the question
  and documents only, not the rewritten queries. A design choice, never tested; our result gives a
  reason for it.
- **JADE** (arXiv 2601.21916). Planner + executors trained jointly (Qwen2.5-7B). Unclear whether
  planner text reaches the answer generator; no analysis of misleading sub-queries.
- **Over-Searching in Search-Augmented LLMs** (arXiv 2601.05503). More searching mainly hurts
  abstention, attributed to retrieved evidence composition; does not look at the model's own queries.
- **Search-by-Answer Bias in Retrieval Models** (arXiv 2611.11396). Dense retrievers favour passages
  naming an answer the model already knows. Retriever side only, but related: claim-like queries that
  name a candidate answer will also pull passages about that candidate.
- **GRASP** (arXiv 2607.10463), **IterCOMP** (arXiv 2608.13588): agentic/iterative multi-hop RAG;
  neither ablates query text in the reader context (IterCOMP passes only evidence to the reader).

## Implications for the paper
1. Frame as: the hand-off format between agents is a design variable; the query trace acts as an
   in-context hypothesis that a small reader anchors on (link to the bias literature above).
2. Must show it on fresh questions (Step 8) and separate two mechanisms: query text in the prompt vs
   the passages those queries retrieve (our hidden-query test already holds the passages fixed).
3. Still to check: citation graph of 2611.05720 and MHGPO, Search-R1-style agents (reader sees its
   own queries by design), MMOA-RAG's generator input.

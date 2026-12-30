# Evaluation

## What has been measured, and what has not

Measured: **retrieval**, on 45 real PDFs, without the reranker, using all-MiniLM-L6-v2 through onnxruntime.
Not measured yet: **answers from a live OpenAI model** (completeness, citation correctness, exactness, verdicts) and the **reranker's effect**. The code for both is here and has been exercised with a stand-in model, which tests the plumbing and says nothing about quality.

## Retrieval results

A question counts as found when a retrieved passage covers a page that holds the answer.

| As the app runs by default | First version (512-token chunks, top 8) | Now (256-token chunks, top 15) |
|---|---|---|
| FinanceBench, 57 questions written by people | 42.1% | **64.9%** |
| This repository's single-document questions, 30 | 70.0% | **86.7%** |
| Average text sent per question | about 3,250 tokens | about 3,000 tokens |

The right *document* was retrieved for 93% of FinanceBench questions before and 95% now, so most of the gain is finding the right page inside a long filing.

For the 14 cross-document and comparison questions, the passages retrieved covered 96% of the documents needed. In the test case, "Which 3 documents mention supply-chain risk, and how do their mitigation strategies differ?", three qualifying documents were found.

### Chunk size

FinanceBench questions. Bigger chunks flatter recall@k because each one carries more text, so compare the column with a fixed 3,000-token budget.

| Chunk / overlap | Retrieval | Recall@10 | Recall in 3,000 tokens | MRR |
|---|---|---|---|---|
| **256 / 32** | **hybrid** | **66.7%** | **70.2%** | 0.212 |
| 256 / 32 | embeddings only | 52.6% | 59.6% | 0.201 |
| 512 / 64 | hybrid | 59.6% | 57.9% | 0.213 |
| 512 / 64 | embeddings only | 47.4% | 54.4% | 0.225 |
| 1024 / 128 | hybrid | 54.4% | 45.6% | **0.291** |
| 1024 / 128 | embeddings only | 50.9% | 49.1% | 0.217 |

This table ranks 60 passages from a wider candidate pool than the app uses, which is why 70.2% is a little above the 64.9% in the first table. Reproduce it with `python scripts/sweep.py --sizes 256 512 1024 --modes dense hybrid --top-k 10 --questions data/benchmarks/financebench.json`.

### How far to trust these numbers

- With 57 questions, one question is 1.8 points. Differences of a few points mean nothing.
- The chunk size and the extra weight for files named in the question were chosen while looking at FinanceBench, so its score is somewhat optimistic. The repository's own questions moved the same way, but nothing was tuned to them.
- About a third of FinanceBench questions still miss the page. They often use finance terms that the page does not ("quick ratio", "capital intensity"), or need a statement whose rows are only numbers. A stronger embedding model or the reranker is the next thing to try.

## The 50-question benchmark

`data/benchmarks/questions.json`: 16 factual, 8 extraction, 8 cross-document, 6 comparison, 6 claims, 6 unanswerable. Each has a gold answer, gold facts, source pages and an evidence quote where one applies.

**The questions and gold answers were written by an AI from the PDFs. A script confirmed that every evidence quote is on its stated page. No person has checked them yet**, and `human_checked` says so. Read them against the PDFs before quoting any score from them. `python scripts/review_benchmark.py` walks you through them one at a time. To draft new ones, use `scripts/build_benchmark.py`.

| Metric | How it is computed | Uses an LLM? |
|---|---|---|
| Retrieval recall | a gold page lies inside a retrieved passage | no |
| Citation precision / recall | cited passages that cover a gold page / gold pages that are cited | no |
| Fact exactness | gold facts found in the answer, ignoring case and commas | no |
| Cross-document recall | gold documents cited, out of the number asked for (`min_docs`) | no |
| Abstention | unanswerable questions that were refused | no |
| Verdict accuracy | claim verdict equals the gold verdict | no |
| Invalid citations | answers where the model cited an id that does not exist | no |
| Completeness, consistency, outside knowledge | a judge model compares the answer with the gold answer | yes: a signal to spot-check |

When something is bad, read them in this order: **retrieval, then citations, then facts, then completeness.** Low retrieval recall is a parsing or search problem. Good retrieval with low citation recall is a prompt or model problem.

## When the app refuses to answer

If nothing retrieved is related to the question, the model is not called. Related means any of: similarity of at least `MIN_DENSE_SCORE`, a positive reranker score, a passage containing most of the question's distinctive words, or the numbered item the question names.

The default threshold is 0.33. The least similar of the 101 answerable questions scored 0.38. Seven of ten unrelated questions ("train timings from Delhi to Agra") were stopped; the other three went to the model.

The gate cannot catch a question that is on topic but unanswerable: all 6 of those passed it, with scores up to 0.73. Refusing them is the model's job, and the abstention metric measures it. Recalibrate the threshold if you change the embedding model.

## Sources

[FinanceBench](https://github.com/patronus-ai/financebench) (Islam et al., arXiv 2311.11944) is by Patronus AI. Its questions are downloaded by `scripts/get_financebench.py` and are not part of this repository.

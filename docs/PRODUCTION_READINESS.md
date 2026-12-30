# Is this production-grade?

**Short answer: not yet.** It is a tested, containerised application that has been run on 45 real PDFs. It is suitable for one person or a small trusted team on one machine. Real multi-user traffic needs the items under "Still missing".

## Verified
| Area | How |
|---|---|
| Parsing 45 real PDFs, about 4,200 pages (papers, 10-Ks, minutes, policy) | All parse without errors. Tables, OCR pages and headings were inspected by sampling, not exhaustively |
| Retrieval | Measured on 57 human-written FinanceBench questions and on the 50-question benchmark in this repository. See [EVALUATION.md](EVALUATION.md) |
| Citations | The model cites ids, the backend resolves them; unknown ids are stripped, quotes are matched verbatim, figures missing from the cited passage are flagged. Unit-tested |
| Failure handling | Bad key, no credit, unknown model, rate limit, timeout, truncated or malformed model output, password-protected PDF, slow OCR page, interrupted indexing. Unit-tested |
| Interface | Clicked through in Chrome against the running containers, with a stand-in for the OpenAI API |
| Docker | Both images build and run together. CI builds them on every push and checks that Tesseract is installed |
| Windows and Linux | CI runs the test suite on both. The OCR test is skipped on Windows, where CI has no Tesseract |

## Not verified
- **Answer quality with a real OpenAI model.** Completeness, citation correctness and claim verdicts have not been scored. Run `python scripts/run_eval.py` with your key.
- **The cross-encoder reranker's effect.** The reported numbers are without it. Run `python scripts/sweep.py` with `ENABLE_RERANKER=true`.
- **The benchmark's gold answers** were written by an AI from the PDFs. A script confirmed that every evidence quote is on its stated page, but a person should still read them (`python scripts/review_benchmark.py`).

## Still missing
1. **Users and permissions.** One shared API key; everyone who has it sees every document. No quotas, rate limiting or audit log.
2. **Scale.** The job list and keyword index live in one process, and Chroma is a local file. More than one worker needs a queue (Redis/Celery), a server-mode vector database and a shared keyword index.
3. **Monitoring.** Logs are structured and `/api/stats` counts tokens since start. There are no metrics, traces, alerts or spending limits.
4. **Prompt injection.** Document text is delimited, cannot forge a source tag or a citation, and the prompts say to ignore instructions in it. There is no adversarial test set against a real model.
5. **Untrusted PDFs** are parsed in the server process. Sandbox the parser before accepting files from strangers.
6. **Parsing limits.** Tables without ruled lines come through as text; equations, footnotes and complex multi-column pages can be out of order; OCR is English only.
7. **Long extractions** run inside one request, up to `EXTRACT_MAX_CHUNKS` passages. Larger jobs belong in a queue.

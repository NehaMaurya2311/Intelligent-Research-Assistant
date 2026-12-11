# Phase 7 synthetic RAG benchmark

## Dataset and scoring

The synthetic dataset has 36 human-annotated questions over three two-page PDFs. Thirty-two are answerable. Four are unanswerable. Categories cover factual, paraphrased, keyword, numerical, methodology, limitation, multi-document, multi-passage, and misleading questions. Each expected quotation is tied to the PDF fingerprint and one-based page. The evaluator checks quotations against the extracted pages before indexing, then records the equivalent chunk IDs for each layout.

A chunk receives relevance credit if its document and page match and it contains the normalized expected quotation. A duplicate occupies a rank without extra credit. Short lists still use K in the precision denominator. A split quotation can be collectively readable across adjacent chunks and still miss this strict per-chunk check.

| Metric | Calculation |
| --- | --- |
| Precision@K | Relevant unique chunks in the first K slots divided by K. |
| Recall@K | Distinct expected evidence units covered in the first K slots divided by all expected units. |
| MRR@K | Average of one divided by the rank of the first hit, with zero for a miss. |
| Hit Rate@K | Fraction of answerable cases with at least one hit. |
| Full evidence@K | Fraction of answerable cases with every annotated unit covered. |

## Local retrieval results

Fourteen configurations ran on the same 36 questions. Each ranking was scored at K=1, 3, and 5. The following rows show K=3 unless indicated. The local CSV records all 42 metric rows.

| Configuration | Precision@K | Recall@K | MRR@K | Hit rate@K | Full evidence@K | Warm median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 800, semantic, K=1 | .656 | .570 | .656 | .656 | .500 | 42.0 ms |
| Fixed 800, semantic, K=3 | .396 | .935 | .807 | 1.000 | .844 | 42.0 ms |
| Fixed 800, hybrid, K=3 | .385 | .898 | .781 | .938 | .844 | 55.4 ms |
| Fixed 800, hybrid reranked, K=3 | .438 | .987 | .938 | 1.000 | .938 | 271.1 ms |
| Fixed 160, hybrid reranked, K=3 | .281 | .646 | .641 | .719 | .594 | 240.8 ms |
| Recursive 160, hybrid reranked, K=3 | .281 | .690 | .667 | .781 | .625 | 225.1 ms |

- At 800 characters each page fit into one chunk. Semantic and reranked retrieval both covered every annotation at K=5. Asking for five of the six indexed pages makes that score easy to reach.
- At 160 characters with reranking, the recursive strategy improved recall over fixed windows in this run. The fixed 160 layout had no single chunk containing the full expected Clay methods quotation for q20.
- Recursive 160 hybrid produced the same scores with overlaps of 0 and 30. Changing the semantic-to-BM25 weights from 1:1 to 2:1 reduced Recall@3 from .518 to .477.
- With recursive 160 reranking, shrinking the candidate pool from 12 to 5 reduced Recall@3 from .690 to .581 and reduced the warm median from 225.1 to 141.3 ms.
- At recursive 65, standalone page-label filtering removed one page-label hit without changing the aggregate scores. Eleven answerable questions had at least one annotated quotation that fit into no single chunk in that layout.
- All four unanswerable queries returned candidates in all 14 configurations. Retrieval rank is a similarity signal. Abstention is evaluated separately.

Embedding initialization took 51.6 s from the existing on-disk cache. The separate cold reranker initialization took 562 ms. For fixed 800 reranking the cached model inference median was 226.8 ms and the vector stage median was 38.7 ms, including encoding the query. The first reranked query took 549 ms after model initialization. Stage medians are measured separately and need not sum to the overall median. Keep the semantic default until a larger corpus confirms whether the extra recall is worth the latency.

## Paired free-plan generation results

The two models were selected explicitly and held fixed: Groq `openai/gpt-oss-120b` and Gemini `gemini-3.5-flash-lite`. Both received the same fixed-800 semantic top-5 rankings. Settings were temperature 0.1, timeout 45 seconds, 2000 output tokens, and zero transport retries. Gemini's adapter ignores temperature for this model. A report can still make a separate schema or citation correction call. The results record call time, retry delays, token usage when supplied, precomputed retrieval, and the estimated single-run end-to-end time. The latter adds measured shared retrieval time to the observed generation-task wall time.

| Case | Groq outcome · model / end-to-end | Gemini outcome · model / end-to-end |
| --- | --- | --- |
| q14, both loam MAE values | Citation rejection · 1.254 / 1.312 s | Correct values and evidence · 1.973 / 2.031 s |
| q30, incompatible numerical comparison | Citation rejection · 1.264 / 1.311 s | Abstained on an answerable question · .533 / .581 s |
| q33, missing clay MAE | Correct abstention · .693 / .740 s | Abstained in words but added a citation and failed the exact abstention check · .732 / .779 s |
| Clay summary | Valid schema and expected nulls, omitted the available title · 1.676 / 2.239 s | Provider server error · .911 / 1.464 s |
| Loam and clay comparison | Rate limit during the second model call · 3.963 / 4.596 s | Provider server error · 1.756 / 2.388 s |

The raw JSON includes per-call token use. For example, q14 reported 1,014 total tokens on Groq and 865 on Gemini. There were zero transport retries. Groq's comparison made a second call during the structured workflow and that call hit the rate limit. Failed reports remain in the denominator of attempted cases. Neither comparison was complete. No causal or numerical cross-study conclusion was accepted from the comparison runs.

## Manual source audit

Ratings use **pass**, **partial**, **fail**, or **unavailable**. Correctness compares the answer with the annotation. Relevance asks whether it actually answers the question. Faithfulness checks every material claim against the retrieved passages. Citation support checks the cited passages, including all parts of a multi-fact claim. No LLM judge was used.

| Returned case | Correctness | Relevance | Faithfulness | Citation support |
| --- | --- | --- | --- | --- |
| Groq q14 and q30 | Unavailable | Unavailable | Unavailable | Fail, app rejected the labels and suppressed the answer |
| Groq q33 | Pass | Pass | Pass | Not applicable for abstention |
| Groq clay summary | Partial, title omitted | Pass | Pass for the filled fields | Pass for the filled fields |
| Gemini q14 | Pass | Pass | Pass | Pass, both values appear in the cited loam results |
| Gemini q30 | Fail, an answer was supported | Partial, refusal addressed the topic but omitted the reason | No factual comparison to review | Not applicable for refusal |
| Gemini q33 | Pass in meaning | Pass | Pass for the absence of a value | The clay results page supports absence of numbers, but the extra citation violates the abstention format |
| Both failed comparisons and Gemini summary | Unavailable | Unavailable | Unavailable | Unavailable |

The report comparison uses the original split, metrics, datasets, and conditions as review criteria. A well-formed table with wrong-source citations, incorrect nulls, or missing synthesis fails deterministic checks. Citation label validity, paper ownership, and exact quote coverage remain separate checks. For example, the automated regression case for a citation on the right page with the wrong passage gives full page credit and zero evidence credit.

## Reproduction and limits

The [bundled dashboard snapshot](docs/benchmarks/phase7) contains aggregate retrieval measures and normalized provider task outcomes from the original Phase 7 runs. It retains failures and timing boundaries. Raw model responses, passage text, prompts, and individual retrieval traces stay in local benchmark output.

See the README for commands. The original outputs are under `data/phase7/retrieval/` and `data/phase7/providers/`, including per-question JSON, CSV, and generated Markdown. The dataset hash in both runs matches the checked-in annotations. Live models are stochastic and free-plan limits can interrupt a repeated run. The fixture corpus is small and some questions reuse evidence. These measurements provide a debugging baseline for later work on chunk boundaries, abstention formatting, and end-to-end citation support.

## Phase 9.1 real-paper reliability

The separate [research-paper annotations](research_assistant/evaluation/research_papers_v1.json) cover 24 questions, with 21 answerable and three unanswerable. PDF fingerprints match the uploads used in the reported UI session. Annotations use one-based physical pages and short passages selected from the documents before running retrieval. The two pinned sources are [Attention Is All You Need, v7](https://arxiv.org/abs/1706.03762v7) and [BERT, v2](https://arxiv.org/abs/1810.04805v2). The PDFs and raw diagnostic results live in the ignored `data/phase91/` directory.

| Layout and mode at K=3, candidate pool 12 for hybrid modes | Precision | Recall | MRR | Hit rate |
| --- | ---: | ---: | ---: | ---: |
| Sorted fixed, semantic | .175 | .429 | .365 | .476 |
| Sorted fixed, hybrid | .222 | .548 | .468 | .571 |
| Sorted fixed, reranked | .270 | .690 | .579 | .714 |
| Blocks and recursive only, semantic | .175 | .476 | .325 | .524 |
| Blocks and recursive only, hybrid | .206 | .500 | .405 | .524 |
| Blocks and recursive only, reranked | .270 | .690 | .579 | .714 |
| Blocks with abstract preference, semantic | .190 | .524 | .373 | .571 |
| Blocks with abstract preference, hybrid | .222 | .548 | .452 | .571 |
| Blocks with abstract preference, reranked | .286 | .738 | .627 | .762 |

At the same K=5, reranked recall rose from .690 to .762. A 20-candidate trial reached .810, compared with .714 at semantic-to-keyword weights of 2:1 and 12 candidates, and .786 with 650-character chunks and 12 candidates. At K=3 the 650-character run reached .667 recall, under the 800-character run's .738. Neither K nor default retrieval mode was raised. Whole-library synthetic scores at K=3 matched the saved Phase 7 Precision, Recall, MRR and Hit Rate in all three modes on the block extraction and recursive split check. The production layout stays opt-in because this is a small corpus and individual cases can regress.

### Failure attribution

- **Main contribution.** The abstract text was extracted and indexed. The fixed-window text contained substantial layout padding, and the title and annotated contribution landed in different chunks. The title-heavy chunk ranked first on BM25 (21.10) and with the cross-encoder (3.33). RRF put attention-visualization examples and a BERT bibliography chunk near the top. The annotated abstract missed rank 10 in all three baseline modes. Block extraction removed layout padding and reduced BERT column mixing. Recursive splitting alone still missed the contribution. A bounded first-page abstract preference for explicit overview queries with one selected paper or an exact filename-title match placed the annotated passage first in all three modes. Bibliography and appendix passages remain searchable, including useful evidence after references.
- **28.4 BLEU.** The fixed baseline found the annotated results passage at ranks 1, 1, and 3 for semantic, hybrid, and reranked retrieval. With the Transformer explicitly selected, reranked results contained only that PDF. The original BERT-only response was not reproduced on whole-library replay. The historical request payload was unavailable, so its document selection cannot be established. The alternative layout moved the reranked results passage to rank 1.
- **Six encoder layers.** The baseline already retrieved the defining page 3 passage at rank 1 in every mode. The historical rejected text was unavailable. In a fresh Groq replay, both the first response and the correction reported six layers with `【S1】`, which the strict ASCII validator rejected. Accepting that exact bracket form and validating the canonical label resolved the repeated failure on a second live replay. The validator still rejects unknown or malformed labels.
- **Bitcoin.** All local modes can retrieve plausible-looking excerpts for an unrelated question. The generation check remains the separate abstention test.

### Timing and truncation

The fixed baseline loaded cached embedding weights in 23.09 s and initialized the cross-encoder in 241 ms. Cached reranked requests had a median of 518 ms, including stage medians of 20 ms for semantic search with query encoding, 74 ms for BM25, and 424 ms for reranking inference. The final public-paper replay loaded embeddings in 10.46 s and initialized its reranker in 232 ms. Its warm Transformer-scoped cross-encoder calls took about 420–695 ms. Different separate runs had different host load, so these timings do not establish speed gains from layout changes. The historical 61.30 s request had no stage trace. Startup, local search, the provider call, and any retry delays cannot be attributed retrospectively. The backend already shares the index and embedding model, and caches the cross-encoder by model name.

The embedding tokenizer's 256-token budget was exceeded by 0 of 202 fixed chunks and 5 of 181 block-based chunks. The reranker saw no over-limit question–passage pairs out of 48 scoped pairs at its 512-token limit. The shorter window was evaluated separately. These checks count tokens without truncating production documents or changing source offsets.

### Live answer audit

Both free-plan providers used one selected public Transformer document, K=5, 12 candidates and zero transport retries. The initial block-only Gemini run falsely abstained on the contribution question. With the abstract preference, the final results were:

| Case | Groq GPT-OSS 20B | Gemini 3.5 Flash-Lite |
| --- | --- | --- |
| Contribution | Attention-only Transformer, page 1 [S1], 0.97 s | Attention-only Transformer, page 1 [S1], 1.66 s |
| BLEU | 28.4, pages 8 and 1 [S1] [S4] [S5], 0.68 s | 28.4 for the big model and 27.3 for the base model, pages 8 and 1 [S1] [S4] [S5], 1.74 s |
| Layers | Initially withheld after two failed formatting attempts totaling 1.23 s. After normalization, 6 layers, page 3 [S1], 0.96 s | 6 layers, page 3 [S1], 1.19 s |
| Bitcoin | Correct abstention, 0.39 s | Correct abstention, 1.84 s |

Timings are provider-call wall time without retry delay. The page 8 results paragraph and table support the BLEU values, and the extra page 1 abstract citation also supports 28.4. The strict annotation is page 8. Final answers covered each annotated passage, and both providers abstained on the unsupported 2025 claim. Correctness is a manual check of these public excerpts. Citation-label and evidence-coverage checks are separate. The sample supports a diagnosis of these cases only.

Groq initially returned a Python TLS connection error. An unauthenticated PowerShell request reached the endpoint and returned HTTP 401, while Python's HTTP client failed certificate verification. A process-local `SSL_CERT_FILE` containing the existing certifi bundle and Windows roots trusted for server authentication restored the connection. TLS verification stayed enabled, and `.env` was preserved. The temporary local bundle is excluded by `data/`. On a managed machine, use its trusted CA bundle for this setting.

### Reproduction

From the repository root, use the Python 3.11.9 environment. Keep the pinned filenames so that exact filename-title matching is reproducible.

```powershell
New-Item -ItemType Directory -Force data/phase91 | Out-Null
Invoke-WebRequest https://arxiv.org/pdf/1706.03762v7 -OutFile 'data/phase91/Attention Is All You Need.pdf'
Invoke-WebRequest https://arxiv.org/pdf/1810.04805v2 -OutFile 'data/phase91/BERT Pre-training of Deep Bidirectional Transformers for Language Understanding.pdf'
$env:HF_HOME = (Resolve-Path data/huggingface).Path
$env:HF_HUB_OFFLINE = '1'  # after both Hugging Face models are cached
$dataset = 'research_assistant/evaluation/research_papers_v1.json'
.\.venv\Scripts\python.exe -m research_assistant.evaluation retrieval --dataset $dataset --output data/phase91/before --top-k 3 5 10
.\.venv\Scripts\python.exe -m research_assistant.evaluation retrieval --dataset $dataset --output data/phase91/after --top-k 3 5 10 --extraction blocks --strategy scholarly
.\.venv\Scripts\python.exe -m research_assistant.evaluation.reliability --layout blocks --output data/phase91/local-trace.json
```

Use `--strategy recursive` for blocks without abstract preference. Repeat the scholarly run with `--mode hybrid-rerank --candidates 20`, `--semantic-weight 2`, or `--chunk-size 650` in separate output directories for the ablations. Omit `--dataset` to replay the Phase 7 fixtures. The focused tool records rankings, filtered scope, stage timings and tokenizer limits. Add `--live groq gemini --confirmed-free` only with confirmed free plans to record exact prompt evidence, raw responses and model timing separately. It reads credentials from local configuration and writes diagnostics under ignored `data/`. [Groq free-plan limits](https://console.groq.com/docs/rate-limits) · [Gemini API pricing](https://aistudio.google.com/docs/pricing)

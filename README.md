# ResearchIQ · Intelligent Research Assistant

A portfolio project for answering questions about research papers with page-level evidence. LangChain retrieves passages from local PDFs for cited answers, structured paper summaries, and cross-paper comparisons. Groq is the default chat provider.

![ResearchIQ overview in Streamlit](docs/screenshots/overview.png)

The [comparison screenshot](docs/screenshots/compare.png) uses synthetic papers and mocked generation. The [evaluation screenshot](docs/screenshots/evaluation.png) shows measured results from the synthetic retrieval benchmark.

## Architecture and results

Streamlit uses HTTP to call FastAPI. PyMuPDF extracts pages, MiniLM embeds chunks on CPU, and Chroma stores excerpts and source metadata. Semantic search is the default. Optional hybrid search fuses semantic and BM25 rankings, and a separate cross-encoder can rerank the candidates. LangChain supplies the selected excerpts to the chat model and returned citation labels are resolved against those excerpts.

The synthetic benchmark covers 36 questions and 14 retrieval configurations. Baseline semantic Recall@3 was 0.935. In the separate 24-question Transformer/BERT study, reranked Recall@5 rose from 0.690 to 0.762 with the opt-in research-paper layout. The [benchmark report](BENCHMARK.md) documents the protocols, provider outcomes, unsuccessful cases, and reproduction commands.

ResearchIQ runs locally. Scanned PDFs need OCR before upload, chat questions run independently, and citation validation checks source labels rather than factual accuracy. Generation sends the question and selected excerpts to the configured provider. The Evaluation page can display bundled benchmark results on a clean clone without API keys.

## Windows setup

Run these commands in PowerShell from the project root.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import research_assistant.ingestion, research_assistant.retrieval, research_assistant.rag, research_assistant.evaluation, research_assistant.api, research_assistant.ui"
```

`python --version` should report `Python 3.11.9`. Running `.venv\Scripts\python.exe` directly selects the isolated interpreter without requiring a PowerShell activation script. The import command should exit silently on success.

## Try PDF ingestion

```powershell
.\.venv\Scripts\python.exe -m research_assistant.ingestion examples/sample-research.pdf --chunk-size 60 --overlap 10
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The demo prints JSON with two pages and six chunks. The first chunk starts at character 0, ends before character 60, and belongs to page 1. The next chunk starts at character 50, so it repeats ten characters from the first. The JSON includes full IDs, filenames, extracted text, and chunk text. Supply several PDF paths after the module name to process a batch. Use quotes around paths that contain spaces. The CLI prints one result per input, writes status logs to stderr, and exits with code 1 if any result needs attention.

### How it works

- `ingest_pdf(path)` validates the PDF, reads at most 25 MiB plus one byte by default, and uses PyMuPDF to extract text from each page. Set `max_bytes` to change the size limit.
- `ingest_pdfs(paths)` returns a result for each path in input order. Expected file errors are reported per input so a corrupt file does not prevent valid files in the batch from being processed.
- `chunk_page(page, config)` slices one page into overlapping character windows. The default is 800 characters with 100 characters of overlap. Use `ChunkConfig(chunk_size=..., overlap=...)` or pass the CLI flags to change them. The overlap must be smaller than the chunk size. Character windows can split a word, and the start and end offsets refer to the extracted page text.
- A document ID is a SHA-256 fingerprint of the PDF bytes. A chunk ID combines that fingerprint with the page number, offsets, and chunk content. The same PDF bytes and chunks keep their IDs across runs and renames, while each result carries its input filename.
- A page with no extractable text and a visible raster image is flagged as likely needing OCR. That rule can flag photos or illustrations and can miss scans with a small text layer. Image-only PDFs return `ocr_required`; mixed PDFs retain their text chunks and return `partial`. A blank PDF returns `no_text`, an empty file returns `empty`, and protected or damaged PDFs receive their own statuses. Ingestion logs include status and counts without extracted text.

## Try semantic retrieval with LangChain

```powershell
$env:HF_HOME = Join-Path (Get-Location) 'data/huggingface'
.\.venv\Scripts\python.exe -m research_assistant.retrieval --store data/chroma-demo index examples/sample-research.pdf
.\.venv\Scripts\python.exe -m research_assistant.retrieval --store data/chroma-demo search "What kept the ground from drying out?" --top-k 1
```

The sample query returned page 1 of `sample-research.pdf`, which says “Shaded plots retained more water than exposed plots.” The first run downloads the public MiniLM model from Hugging Face. The model runs on CPU, and subsequent runs can reuse the cached files. Chroma saves the demo index under `data/chroma-demo`, so the search can reopen it in a separate process. The CLI defaults to `data/chroma` when neither `--store` nor the PowerShell environment variable `$env:RESEARCH_CHROMA_DIR` is set. Use `--document-id ID` after the query to filter results to one PDF fingerprint.

`chunks_to_documents()` copies the chunk text into LangChain's `page_content`, with all other chunk fields in `metadata`. The separate `split_pages_recursively()` option uses LangChain's `RecursiveCharacterTextSplitter` to prefer paragraph, line, or word breaks. It splits each page independently and carries its offsets into the resulting Documents. To try it, add `--strategy recursive` before both `index` and `search`. Set `--chunk-size` and `--overlap` in the same position on both commands to use different settings.

`HuggingFaceEmbeddings` turns text into numbers that represent its meaning. It uses `sentence-transformers/all-MiniLM-L6-v2` at revision `c9745ed1d9f207416be6d2e6f8de32d1f16199bf` for both chunks and questions. Chroma stores those vectors with their text and source metadata. The LangChain retriever, created with `as_retriever()`, compares the query vector with the stored vectors and returns the closest Documents when you call `invoke()`.

Collections are separated by the active model revision, chunking strategy, size, and overlap. Indexing the same chunk ID again updates its record. An exact byte-for-byte copy under a different name shares the same IDs, so the last indexed filename is retained. Edited PDF bytes create a new document ID.

## Ask a question with RAG

If you do not already have a local `.env`, copy `.env.example` to `.env`. Set `GROQ_API_KEY` in that file. Git ignores `.env`. The optional `GROQ_MODEL` value defaults to `openai/gpt-oss-20b` and `RESEARCH_RAG_TOP_K` defaults to 3. Process environment values take precedence, and `--top-k` overrides both places for the current command. The [Groq rate limits](https://console.groq.com/docs/rate-limits) list free-plan availability.

After running the indexing command above, try these questions from the project root.

```powershell
$sampleId = (Get-FileHash examples/sample-research.pdf -Algorithm SHA256).Hash.ToLowerInvariant()
.\.venv\Scripts\python.exe -m research_assistant.rag --store data/chroma-demo --document-id $sampleId "What kept the ground from drying out?"
.\.venv\Scripts\python.exe -m research_assistant.rag --store data/chroma-demo --document-id $sampleId "Who was the first person to walk on the Moon?"
```

Use the same store and chunk settings for indexing and answering. The document filter bounds this demo to the bundled sample. Embedding and retrieval run locally. The question and selected PDF excerpts are sent to Groq for generation.

The first live query returned “Shading kept the ground from drying out, as shaded plots retained more water than exposed plots. [S1]” and resolved `S1` to `sample-research.pdf`, page 1. The unrelated query returned “The answer cannot be found in the provided documents.” with an empty citation list.

`answer_question()` retrieves chunks before composing the model input. It takes the highest-ranked passages that fit a 12,000-byte evidence budget and assigns each a short label. `ChatPromptTemplate` keeps the instructions in a system message and places PDF text in a separate JSON evidence section. LCEL connects the prompt, `ChatGroq` at temperature 0.1, and `StrOutputParser` using the pipe operator. The CLI returns the answer, cited labels, and each supplied source's text and metadata.

Citation validation checks whether every inline label maps to a supplied chunk. It suppresses answers with missing, unknown, or malformed labels. Whether a passage actually supports the claim still requires reading the evidence. Empty retrieval skips generation. When the model reports insufficient evidence, the CLI returns that status and an empty citation list.

## Compare retrieval modes

Run these commands from the project root. Set `HF_HOME` as shown above to reuse the local model cache.

```powershell
$sampleId = (Get-FileHash examples/sample-research.pdf -Algorithm SHA256).Hash.ToLowerInvariant()
$env:RESEARCH_CANDIDATE_K = '5'
.\.venv\Scripts\python.exe -m research_assistant.retrieval --store data/chroma-recursive-demo --strategy recursive --chunk-size 65 --overlap 10 index examples/sample-research.pdf
foreach ($mode in 'semantic', 'hybrid', 'hybrid-rerank') {
    .\.venv\Scripts\python.exe -m research_assistant.retrieval --store data/chroma-recursive-demo --strategy recursive --chunk-size 65 --overlap 10 search --mode $mode --top-k 2 --document-id $sampleId --details "What kept the ground from drying out?"
    .\.venv\Scripts\python.exe -m research_assistant.rag --store data/chroma-recursive-demo --strategy recursive --chunk-size 65 --overlap 10 --mode $mode --top-k 2 --document-id $sampleId "What kept the ground from drying out?"
}
Remove-Item Env:RESEARCH_CANDIDATE_K
```

The same commands accept the unrelated Moon question from the RAG example. The search output lists each stage in rank order and includes the passage text, filename, page, IDs, and offsets. The RAG command passes the final top-k to the same citation-validation pipeline.

- **Semantic** uses the existing Chroma retriever to compare the query and passage embeddings. Its LangChain retriever returns an ordered list of Documents without raw distances.
- **Hybrid** adds LangChain's `BM25Retriever` using `rank-bm25`. BM25 ranks exact terms using their frequency, rarity, and passage length. Weighted reciprocal rank fusion (RRF) adds `weight / (60 + rank)` from each ranked list for a chunk. Ranks start at one. Counting each stable chunk ID once per list lets passages rank highly when both methods find them. The project uses a small RRF function to report the exact fusion scores and keep source metadata intact.
- **Hybrid with reranking** scores each candidate and query together with the CPU cross-encoder `cross-encoder/ms-marco-MiniLM-L6-v2`, then sorts by its score. The model loads on the first reranking request and stays cached within the process. Its raw scores are model outputs, and neither they nor BM25 or RRF scores are probabilities.

Set `RESEARCH_RETRIEVAL_MODE` to choose the default mode. `--mode` overrides it. Set `RESEARCH_CANDIDATE_K` to bound the hybrid pool, `RESEARCH_SEMANTIC_WEIGHT` and `RESEARCH_KEYWORD_WEIGHT` to adjust fusion, and `RESEARCH_RERANK_MODEL` to choose a compatible cross-encoder. `--top-k` controls the final result count.

Chroma is the source of truth for both methods. Each hybrid query builds a BM25 snapshot of the current chunks with the same document filter used by semantic search. This keeps adds and deletes visible on subsequent searches and costs more as the filtered collection grows. To remove a PDF, run the retrieval module with the same store and chunk settings and the subcommand `delete DOCUMENT_ID`.

Retrieval timing covers search, BM25 snapshot construction and fusion, plus model loading and inference when reranking is used. It excludes opening the index, initial embedding model setup, and Groq generation. The sample demonstrates behavior on one PDF. Accuracy comparisons require the planned evaluation dataset.

In the verified run with five hybrid candidates and two final chunks, semantic search cited the shading evidence on page 1. Both hybrid variants placed that evidence third, so it was outside the two passages sent to Groq. Both returned insufficient context, as did all three modes for the Moon question.

| Mode | Shading query | Moon query |
| --- | ---: | ---: |
| Semantic | 57.4 ms | 188.2 ms |
| Hybrid | 206.0 ms | 104.1 ms |
| Hybrid with reranking | 856.8 ms (first model load) | 226.8 ms (cached model) |

### Phase 5.1 retrieval quality review

The sample PDF has page labels in separate footer blocks. Recursive splitting at 65 characters separated the labels from the evidence. For the shading question, semantic search supplied `Page 1` even though it shared no query terms. BM25 matched two other passages on the word “the”. With equal weights, RRF put the first BM25-only hit ahead of the shading passage, which was second on the semantic list. The cross-encoder then scored `Page 1` at −9.8335 and the shading passage at −10.3328. The application passed question-first pairs and sorted scores from highest to lowest.

Retrieval now skips standalone labels such as `Page 1` and `Page 2 of 10`. Semantic retrieval widens the search to fill any displaced slots. The filter applies to existing Chroma collections and preserves the original text, IDs, and offsets of returned passages. The two sample headings differ by page, so the review kept them. Footer text inside a substantive passage also stays intact.

I checked whether a final passage contained the expected evidence on its source page for six questions. These included two phrasings of the shading question, a measurement question, the exact terms “soil moisture”, a citation question, and a question about page metadata. I also inspected two unrelated questions about the Moon landing and Eiffel Tower. They have no supporting passage in this PDF. Their retrieved context is recorded alongside the answerable cases. This review measures retrieval coverage and uses no LLM calls.

| Chunking at top-2 | Semantic | Hybrid | Hybrid + reranking |
| --- | ---: | ---: | ---: |
| Recursive 65, before → after | 6/6 → 6/6 | 5/6 → 5/6 | 5/6 → 6/6 |
| Fixed 65, before → after | 5/6 → 5/6 | 5/6 → 5/6 | 5/6 → 5/6 |
| Fixed 800, before → after | 6/6 → 6/6 | 6/6 → 6/6 | 6/6 → 6/6 |

At 65 characters, fixed windows split “original PDF page” across two chunks, so no single returned chunk contained the expected citation phrase. At 800 characters, each sample page fit in one chunk. For recursive splitting after the filter, increasing final top-k from 2 to 3 or using 2:1 semantic-to-BM25 weights recovered the shading passage in plain hybrid search. Increasing candidates from five to eight at top-2 or favoring BM25 2:1 still missed it. The defaults remain unchanged.

The post-change shading run took 103.4 ms on the first semantic request and 53.3 ms on repeat. Hybrid took 122.0 ms and 115.4 ms. The first reranking request took 1,058.0 ms with the cross-encoder load, and its repeat took 213.1 ms with the model cached. Embedding model initialization was measured separately at 36.2 s. These are measurements from one local run. The workspace reports under `data/retrieval-review-before.json` and `data/retrieval-review-after.json` contain per-question ranks, scores, timings, and evidence checks.

## Summarize and compare papers

The bundled loam and clay studies are synthetic test fixtures. After setting up the model cache and Groq credentials as described above, index both fixtures in one collection.

```powershell
.\.venv\Scripts\python.exe -m research_assistant.retrieval --store data/chroma-paper-demo index examples/synthetic-loam-study.pdf examples/synthetic-clay-study.pdf
$loam = (Get-FileHash examples/synthetic-loam-study.pdf -Algorithm SHA256).Hash.ToLowerInvariant()
$clay = (Get-FileHash examples/synthetic-clay-study.pdf -Algorithm SHA256).Hash.ToLowerInvariant()
.\.venv\Scripts\python.exe -m research_assistant.rag --store data/chroma-paper-demo --summarize $loam --top-k 2
.\.venv\Scripts\python.exe -m research_assistant.rag --store data/chroma-paper-demo --compare $loam $clay --top-k 2
```

Provide two or more distinct IDs after `--compare`. The existing positional question command still works. Semantic retrieval is the default. You can pass `--mode hybrid` or `--mode hybrid-rerank` and set `--top-k` to control how many passages each section query retrieves for each paper. Use the same store and chunk settings as indexing.

The summary JSON provides twelve fields, from title through future research. The comparison JSON includes a table with one row per topic and one cell per document ID. It also provides similarities, differences, supported conflicting findings, and a short synthesis. `null` means the available evidence did not support a value. An empty conflict list means the evidence did not establish a conflict under comparable conditions.

The application retrieves evidence for each section using one paper ID at a time. It gives each paper the same evidence budget and takes the first-ranked results across sections before lower-ranked results. The LangChain prompt separates untrusted PDF text from instructions. ChatGroq returns a Pydantic-validated schema through LCEL. `RESEARCH_PAPER_OUTPUT=json` or `--paper-output json` selects prompt-guided JSON with the same schema and validation.

The source map uses unique labels across all selected papers. Each table cell can cite only its own paper, and each cross-paper claim must cite at least two papers. Cross-paper synthesis uses qualitative language. Individual cells can report a paper's own numeric results. A report that fails validation gets one correction attempt with the same evidence. Citation validation checks source labels and paper attribution. Whether the passage supports the claim requires reading it. Similarity search can miss relevant sections, so `null` reflects the evidence available to the model.

The live GPT-OSS 20B summary filled all twelve loam fields. A live GPT-OSS 120B comparison returned two sources per paper and `null` for the clay evaluation metric. The loam fixture favored random forest on its controlled test split, while the clay fixture favored ridge regression on its held-out rainfall events. Their setups differ and the clay fixture gives no numerical result, so the comparison reports the outcomes separately. Earlier attempts showed both provider rate limiting and plausible prose that went beyond the cited text, which the manual source audit identified.

## Switch LLM providers

Groq is the default. The same question, summary, and comparison commands use the selected LangChain chat adapter. Environment values take precedence over the ignored local `.env`. Add or update settings in your existing file without replacing it. Only the active provider's key is required.

| `LLM_PROVIDER` | Optional adapter | Key and model |
| --- | --- | --- |
| `groq` | Included in `requirements.txt` | `GROQ_API_KEY`. Model order is `LLM_MODEL`, then `GROQ_MODEL`, then `openai/gpt-oss-20b`. |
| `gemini` | `langchain-google-genai==4.5.4` | `GOOGLE_API_KEY` for the Gemini Developer API. Set `LLM_MODEL` to an available model, such as `gemini-3.5-flash-lite` on a confirmed free project. |
| `openai` | `langchain-openai==1.8.7` | `OPENAI_API_KEY` and an explicit `LLM_MODEL` when you choose to use this account. |
| `anthropic` | `langchain-anthropic==1.9.0` | `ANTHROPIC_API_KEY` and an explicit `LLM_MODEL` when you choose to use this account. |
| `ollama` | `langchain-ollama==1.2.0` | An already installed model name. The default endpoint is `http://localhost:11434` and can be set with `OLLAMA_BASE_URL`. |

Install only the adapter you need, or use `requirements-providers.txt` for all optional adapters. For example, to use Gemini in this PowerShell session and then return to Groq:

```powershell
.\.venv\Scripts\python.exe -m pip install langchain-google-genai==4.5.4
$env:LLM_PROVIDER = 'gemini'
$env:LLM_MODEL = 'gemini-3.5-flash-lite'
.\.venv\Scripts\python.exe -m research_assistant.rag --store data/chroma-demo "What kept the ground from drying out?"
$env:LLM_PROVIDER = 'groq'
Remove-Item Env:LLM_MODEL
```

Use `LLM_TEMPERATURE` (default `0.1`), `LLM_TIMEOUT` (seconds, default `30`), and `LLM_MAX_RETRIES` (default `1`, range `0–5`) to configure calls. Some models use fixed sampling settings. For example, the Gemini 3.5 Flash-Lite adapter reports that it ignores temperature. Save future API keys only in your local `.env` or process environment. Before running a hosted model, check the account's billing tier and model availability. API keys alone do not indicate billing status.

### Phase 6.1 implementation notes

- The initializer imports one provider. All three RAG tasks reuse their existing prompts, retrieval, and citation validators. Paper reports try native schema output first and fall back to prompt-guided JSON with the same model when the adapter rejects the schema or returns an invalid shape. Authentication, rate-limit, and server errors follow the normal error path.
- One retry policy handles transient errors with bounded exponential backoff. It honors short numeric `Retry-After` values and surfaces longer waits. Gemini counts total SDK attempts, so the adapter uses one underlying attempt for each application call. Errors shown in the CLI use fixed messages without SDK diagnostics or credentials.
- The Phase 6 source review found an invented setting detail and prose that generalized across the loam and clay experiments. Prompts now keep conclusions within each study's conditions and require synthesis to label reported comparisons and inferences. The validator rejects unlabeled synthesis and missing synthesis when both papers report objectives or findings. Schema and citation checks still leave factual review to the reader.

#### Live fixture checks

The account owner confirmed both plans were free. The same loam question, clay summary, and two-paper comparison used the existing synthetic fixture index. Times below are elapsed CLI task times in one process, with the embedding model already loaded. A task can include a report correction, so these are individual observations rather than provider speed estimates.

| Task | Groq | Gemini 3.5 Flash-Lite |
| --- | --- | --- |
| Loam mean absolute error question | GPT-OSS 20B, 2.35 s after an initial citation rejection. Reported 3.2 and 4.7 percentage points with `[S1]`. | 6.38 s. Reported the same values and cited the loam results page. |
| Clay summary | GPT-OSS 20B, 4.27 s. Native schema output, with missing metric and future work as `null`. | 8.75 s after an initial server error. Native schema output with the same two missing fields. It included the fixture banner in the title. |
| Two-paper comparison | GPT-OSS 20B hit rate limits twice. A separate explicit GPT-OSS 120B selection completed native schema output in 6.95 s, with labeled synthesis and a `null` clay metric. | The first native table took 4.46 s and preserved the missing metric but omitted synthesis. After the synthesis requirement was tightened, subsequent attempts ended with server errors. |

The audit resolved 62 citation occurrences to the expected documents. The Groq synthesis cited results pages for a sentence that also mentioned the forecast horizon, which was stated on the methods pages. This is an example of correct paper attribution with incomplete claim support. The full local run trace is in `data/phase61-live.json`. OpenAI, Anthropic, and Ollama used mocks. No local models were installed for this phase.

## Run the Phase 7 benchmark

The [synthetic dataset](research_assistant/evaluation/synthetic_v1.json) has 36 questions across the three bundled PDFs. Each answerable case links a human-written expected answer to independently chosen quotations and one-based PDF pages. The loader checks file fingerprints, question IDs, and quotations against the original PDF. The output maps each quotation to matching chunk IDs for the specific experiment.

```powershell
$env:HF_HOME = Join-Path (Get-Location) 'data/huggingface'
.\.venv\Scripts\python.exe -m research_assistant.evaluation retrieval --matrix --output data/phase7/retrieval
```

The retrieval command makes no LLM calls. The matrix compares all three retrievers and varies chunk strategy, window size, overlap, RRF weights, candidate pool, final top-k, and page-label filtering. Use `--mode`, `--strategy`, `--chunk-size`, `--overlap`, `--candidates`, `--top-k`, and the two weight flags for a single configuration. The benchmark indexes the fixtures in memory and leaves existing indexes and retrieval defaults unchanged.

Use the following live commands only after confirming the selected accounts and models are free. `generation` accepts one explicit provider and `providers` accepts one Groq model and one Gemini model. Each runs three questions, one clay summary, and one two-paper comparison.

```powershell
$env:LLM_MAX_RETRIES = '0'
$env:LLM_TEMPERATURE = '0.1'
$env:LLM_TIMEOUT = '45'
.\.venv\Scripts\python.exe -m research_assistant.evaluation generation --confirmed-free --provider groq=openai/gpt-oss-120b --top-k 5 --output data/phase7/generation
.\.venv\Scripts\python.exe -m research_assistant.evaluation providers --confirmed-free --provider groq=openai/gpt-oss-120b --provider gemini=gemini-3.5-flash-lite --top-k 5 --output data/phase7/providers
```

Use only one of those commands unless you intend to repeat the Groq run. The paired runner precomputes a shared set of retrieval results so both models see the same passages. JSON records per-question metrics, timings, provider usage when available, and failed or incomplete responses. CSV and Markdown provide readable summaries. See [BENCHMARK.md](BENCHMARK.md) for metric formulas, the completed runs, and the manual review.

## Start the local API

Use one worker bound to loopback. The server loads embeddings when a request first needs the index. The health check reports API liveness.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:HF_HOME = Join-Path (Get-Location) 'data/huggingface'
.\.venv\Scripts\python.exe -m uvicorn research_assistant.api.app:app --host 127.0.0.1 --port 8000
```

The local server is at `http://127.0.0.1:8000`. Swagger UI is at `/docs` and OpenAPI JSON at `/openapi.json`. They show validated request bodies, examples, and response schemas. Use the local binding because the API has no authentication. It validates local Host headers and blocks cross-origin writes when the browser sends an Origin header. CORS stays disabled.

| Route | Request and result |
| --- | --- |
| `GET /health` | API liveness. |
| `GET /providers` | Adapter installation, credential presence, and default model availability flags. |
| `POST /documents/upload` | Repeat the multipart field `files` for up to eight PDFs. Returns per-file outcomes. |
| `GET /documents` | Document IDs, filenames, indexed pages, and chunk counts. |
| `GET /documents/{document_id}` | Metadata for a single indexed PDF. |
| `DELETE /documents/{document_id}` | Delete only that document's chunks. Returns 204. |
| `POST /query` | Send `question` and optional `document_ids`. Returns answer status, cited passages, model, retrieval settings, and latency. Omit document IDs to search the whole index. |
| `POST /summarize` | Send one `document_id`. Returns a structured summary with citations and nulls for unavailable fields. |
| `POST /compare` | Send at least two distinct `document_ids`. Returns a structured table and synthesis, with a status flag for incomplete reports. |
| `GET /evaluation/results` | Reads the existing retrieval and provider JSON files. Returns a partial response when one is missing and 404 when neither is available. |

In another PowerShell session:

```powershell
curl.exe -F 'files=@examples/sample-research.pdf' http://127.0.0.1:8000/documents/upload
$id = (Get-FileHash examples/sample-research.pdf -Algorithm SHA256).Hash.ToLowerInvariant()
$body = @{ question = 'What kept the ground from drying out?'; document_ids = @($id); mode = 'semantic'; top_k = 3 } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/query -Method Post -ContentType 'application/json' -Body $body
Invoke-RestMethod http://127.0.0.1:8000/evaluation/results
```

Question, summary, and comparison bodies accept `mode`, `top_k`, `candidate_k` for hybrid modes, and optional `provider` and `model`. Semantic search is the request default. Groq is the default provider unless it is changed in local configuration. Request overrides go to the model initializer without writing to the process environment. Provider availability flags describe configuration only. A generation request sends the question and selected excerpts to its configured provider and is subject to that account's terms and quotas.

For example, a query body can include `"provider": "gemini", "model": "gemini-3.5-flash-lite"` when that adapter and credential are configured. Later requests still follow the local default.

The API defaults to the fixed 800-character, 100-overlap collection in `RESEARCH_CHROMA_DIR` and uses Chroma metadata as the document catalog. Upload filenames are sanitized for display, and the shared PDF parser checks the bytes. The API retains searchable chunks rather than source PDF files. Duplicate bytes keep the original indexed filename. Image-only scans return an OCR-required outcome. Mixed scans retain searchable pages and report the pages that need OCR. A new document returns 201, duplicates return 200, and a multi-file upload with failures returns 207 with per-file statuses.

Set `API_MAX_UPLOAD_BYTES` (default 25 MiB), `API_MAX_REQUEST_BYTES` (default 64 MiB including multipart overhead), and the optional `API_BENCHMARK_DIR` override in your local environment or ignored `.env`. FastAPI limits the multipart parser and total body size before handing files to the synchronous worker. The worker serializes PDF parsing and index operations, shares the embedding model and index, and releases storage locks before calling the LLM.

Errors use an `error` object with a `code` and `message`. Examples include 422 for invalid input, 429 for upstream rate limits, 503 for missing provider configuration, and 504 for a provider timeout. Citation rejection returns `invalid_citations` and suppresses the generated answer. An incomplete comparison returns `incomplete` with a warning. Upstream error bodies and user-provided validation values stay out of the response.

All 77 tests passed on Python 3.11.9, including 17 API tests, and pip check found no broken dependencies. The Windows verification sandbox allowed a loopback bind but stalled Python's event-loop socket pair. Running TestClient and the Uvicorn smoke test outside that sandbox resolved the stall. The smoke test used cached embeddings, a dedicated persistent index, and saved benchmark files. Generation endpoint tests used mocked providers.

## ResearchIQ workspace

From the repository root, open two PowerShell terminals. Install the pinned dependencies with `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.

```powershell
# Terminal 1
.\.venv\Scripts\python.exe -m uvicorn research_assistant.api.app:app --host 127.0.0.1 --port 8000

# Terminal 2
.\.venv\Scripts\python.exe -m streamlit run research_assistant/ui/app.py --server.address 127.0.0.1 --server.port 8501
```

Open [ResearchIQ](http://127.0.0.1:8501) or inspect the [FastAPI contract](http://127.0.0.1:8000/docs). The frontend uses `http://127.0.0.1:8000` by default. To use another local API port, run `$env:RESEARCHIQ_API_URL = "http://127.0.0.1:8766"` in the Streamlit terminal before startup.

| Page | Workflow |
| --- | --- |
| Overview | See API-backed library totals, provider configuration and saved benchmark availability. |
| Document Library | Drag in PDFs, index an explicit batch, inspect document metadata and confirm removal. |
| Ask AI | Search selected papers or the whole index, then expand cited and other retrieved passages separately. |
| Summarize | View the fields returned by the API and download a completed report in Markdown or JSON. |
| Compare Papers | Compare two or more papers in a scrollable table, read synthesis and cited evidence, and export a completed report in Markdown, CSV or JSON. |
| Evaluation | Filter saved synthetic retrieval experiments and inspect provider task outcomes, metrics, timings and failure cases. |

`ui/app.py` owns navigation and Session State. `ui/api_client.py` sends HTTP requests to FastAPI. `ui/reports.py` formats API responses and exports, and `ui/analytics.py` builds Plotly charts from saved results. The navy sidebar and off-white work area use Streamlit's theme configuration. Custom CSS targets the workspace's own HTML classes. Visual verification targets the shipped light desktop theme.

Streamlit runs the page script again after widget interactions. Session State keeps chat entries, reports and library snapshots in the current browser session. Generation and mutations run only on explicit submission. Each question is sent independently and the API returns the elapsed time for the full request. The library stores an index of excerpts and page metadata. Open evidence cards to read available passages.

The sidebar shows the backend's adapter and credential flags for Groq, Gemini, OpenAI, Anthropic and Ollama. Those flags describe local configuration. Leave Model ID blank to use the backend default for the selected provider, or enter a model ID configured for that provider and covered by your account. The UI has no API key fields. Keep provider keys in the backend's ignored `.env` or process environment. Groq and semantic retrieval are the project defaults.

Evaluation reads saved results from the API. By default it prefers each local result under `data/phase7/` and falls back to the bundled snapshot for missing files. Setting `API_BENCHMARK_DIR` explicitly uses that directory alone. See [BENCHMARK.md](BENCHMARK.md) for the commands that create the reports. Retrieval recall measures evidence coverage. Answer checks and their limitations appear separately. Failed or incomplete provider cases remain in the results table, and comparative timing charts use matched completed cases.

### Frontend verification

The suite contains 82 tests on Python 3.11.9, including the original 77 and five frontend checks. Run `.\.venv\Scripts\python.exe -m unittest discover -s tests` and `.\.venv\Scripts\python.exe -m pip check` from the repository root. AppTest exercises widget interactions and Session State with mock backend responses.

The local Chrome smoke tests used FastAPI on port 8766 and Streamlit on port 8767. They indexed both bundled synthetic papers through the UI, listed and inspected their metadata, rendered saved Phase 7 charts, and removed one selected paper after confirmation. The embedding model came from the local cache and the tests used isolated Chroma directories. A mocked LangChain model also exercised the cited answer, incomplete summary, and two-paper comparison with a missing metric and CSV download. These checks used no external generation or benchmark requests. Selected captures are included under `docs/screenshots/`.

During development, AppTest resolved the script path relative to the test file, so the test entry now uses that base. The HTTP error test uses its own mock scope to exercise the actual client. The browser inspection also identified a clipped document ID in a narrow details column, which now wraps. Early browser automation attempts timed out during widget reruns. A fresh browser session verified the comparison by closing the picker between selections and waiting for the report and download before navigating away.

### Opt-in research-paper layout

Phase 9.1 adds a block-based PDF layout for papers with substantial visual padding or multi-column text. In the backend terminal, set `$env:API_PDF_LAYOUT = 'blocks'` before starting Uvicorn, then re-upload the original PDFs. This uses a separate Chroma collection. The original collection is preserved. Set `$env:API_PDF_LAYOUT = 'sorted'` and restart the API to return to it. Document IDs still come from the PDF bytes. Chunk IDs and character offsets in the new collection follow its own extracted text. The two layouts have separate libraries, and the API retains excerpts, so re-upload requires the original PDF files.

The opt-in layout compacts each PDF text block and uses the existing LangChain recursive splitter. A standalone first-page Abstract heading identifies an overview passage. Questions asking for the main contribution, idea, purpose, objective or innovation can prioritize that passage when a single paper is selected or the filename title appears in the question. All modes still honor document selection. Bibliographies and appendices remain searchable.

The answer pipeline accepts canonical labels, comma-separated groups, and the unambiguous Groq form `【S1】`, which it renders as `[S1]`. If validation fails, it attempts one correction with the original passages and permitted labels. Citation resolution and factual support remain separate. The UI distinguishes a withheld answer, insufficient supporting evidence and a provider error. See the [real-paper benchmark](BENCHMARK.md#phase-91-real-paper-reliability) for failure attribution, timings, comparisons, and reproduction commands.

Phase 9.1 verification passed all 90 automated tests on Python 3.11.9 and pip check. A FastAPI smoke test uploaded both public PDFs to an isolated blocks collection and replayed all four reported questions in each retrieval mode. It used real retrieval and mocked generation. The free Groq and Gemini runs used the same public evidence in the separate diagnostic command.

## Package boundaries

| Package | Responsibility |
| --- | --- |
| `ingestion` | Turn PDFs into text chunks with document and page metadata. |
| `retrieval` | Index LangChain Documents in Chroma, fuse semantic and BM25 rankings, and optionally rerank. |
| `rag` | Generate grounded answers, paper summaries, and comparisons with ChatGroq and validate their citations. |
| `evaluation` | Measure search, citation, answer quality, and latency independently of the UI. |
| `api` | Expose the workflow with FastAPI. |
| `ui` | Present the workflow in Streamlit through the API. |

Keeping page metadata with each chunk makes citations traceable after ranking. Separating the application logic from the API and UI lets the same pipeline run in evaluation scripts and in the deployed app.

## Repository files

| File | Purpose |
| --- | --- |
| `requirements.txt` | Pins PyMuPDF, LangChain packages, and Sentence Transformers. Tests use Python's built-in `unittest`. |
| `.gitignore` | Excludes virtual environments, secrets, uploads, indexes, and local tooling artifacts. |
| `.env.example` | Documents local data and Chroma paths. The CLI reads its Chroma override from the process environment. |
| [AGENTS.md](AGENTS.md) | Development conventions and phase approval rules. |
| [PROJECT_PLAN.md](PROJECT_PLAN.md) | Implementation sequence and exit checks for each phase. |

# Solari Support Ticket Similarity Assistant

## Purpose and architecture
Solari receives approximately 150 tickets/day. This local decision-support prototype retrieves similar historical tickets and recorded resolutions to reduce repeated troubleshooting and improve consistency. Agents validate every resolution.
Streamlit → search service → selected retrieval strategy → relevance policy → ranked results. Historical subject/description indexes and embeddings are built once and cached; resolution notes are not indexed.
Stack: Python, Streamlit, NumPy, scikit-learn, rank-bm25, PyTorch (CPU), Sentence Transformers (all-MiniLM-L6-v2, 384 dimensions), JSON, pytest.
Semantic retrieval is the provisional default. TF-IDF, BM25 and hybrid RRF remain selectable. No custom training, paid LLM API or vector database is required.

## Requirements-to-code map (key review files)
| Requirement | Implementation / evidence |
|---|---|
| Architecture, assumptions, trade-offs | SOLUTION_DESIGN.docx |
| Enter ticket, choose strategy and top K, review results | app.py |
| Search orchestration and resolution presentation | src/agent_search_service.py |
| Load historical tickets | src/ticket_utils.py |
| Statistical lexical retrieval | src/retrievers/tfidf.py |
| Keyword ranking | src/retrievers/bm25.py |
| Semantic similarity | src/retrievers/semantic.py |
| Hybrid rank fusion | src/retrievers/hybrid.py |
| Relevance safeguards | src/relevance.py |
| Comparative benchmark | benchmark.py |
| Threshold sensitivity | calibrate.py |
| Ranking metrics | src/metrics.py |
| Search behavior and resolution withholding | tests/test_search_service.py |
| Retrieval and fusion validation | tests/test_retrievers.py |
Additional tests: tests/test_relevance.py and tests/test_metrics.py. The benchmark/demo use src/search_service.py; the UI uses src/agent_search_service.py.

## Install and run
Extract the submission ZIP and open a terminal in the directory containing app.py.
Python 3.14.5 was used on macOS; other platforms and versions are not yet verified.
```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows CMD: .venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
First execution downloads the pretrained model from Hugging Face; internet access is required unless dependencies and model are cached.
Open http://localhost:8501. Select an example or enter a subject and description, choose a retrieval strategy and result count, then click Find similar tickets.
Required runtime fixtures: data/tickets.json, data/new_tickets.json and evaluation/challenge_tickets.json. Evaluation also requires the corresponding ground-truth JSON files.

## Relevance policy
| Semantic similarity | Classification | Resolution behavior |
|---|---|---|
| >= 0.80 | Strong | Display for human validation |
| >= 0.45 and < 0.80 | Related | Explicit review with warning |
| < 0.45 | Insufficient | Withhold |
Thresholds are provisional heuristics, not probabilities of correctness. Similar symptoms do not establish identical root causes. Related matches can be wrong.

## Tests and reproducible evaluation
```bash
python -m pytest tests -q
python -m pip check
python baseline.py
python evaluate.py
python benchmark.py
python benchmark.py --queries evaluation/challenge_tickets.json --labels evaluation/challenge_ground_truth.json --output evaluation/challenge_results.json
python calibrate.py
```
Local verification: 38 tests passed; no broken requirements reported. Tests cover retrieval, RRF, metric calculations, relevance boundaries, withholding and avoidance of redundant semantic inference. Benchmark and calibration scripts generate evaluation outputs.

## Observed results
40 historical tickets, four supplied incoming tickets, ten synthetic challenge queries. Ranking quality below is measured over seven challenge queries with relevant historical matches.
| Strategy | Hit@1 | Hit@3 | MRR@3 | p95 retrieval |
|---|---:|---:|---:|---:|
| TF-IDF | 71.43% | 85.71% | 0.7857 | 0.280 ms |
| BM25 | 71.43% | 85.71% | 0.7857 | 0.091 ms |
| Semantic | 85.71% | 100% | 0.9286 | 2.546 ms |
| Hybrid | 85.71% | 100% | 0.9048 | 2.619 ms |
Hit@K is the fraction of positive queries with a relevant result in the first K positions; MRR rewards earlier relevant results. Latency is warmed local retrieval, excluding initialization, network and UI overhead.
A semantic threshold of 0.50 yielded F1 0.80 with two false-positive candidate presentations. The revised progressive-disclosure policy has not been independently validated.

## Trade-offs, gaps and next steps
Pretrained embeddings handle paraphrases without training; BM25 helps technical keywords. Semantic retrieval had the highest observed MRR, but the small manually labeled synthetic dataset cannot establish production accuracy. In-memory indexes minimize prototype complexity. Returning recorded notes avoids generated-answer hallucinations and LLM costs.
Exact error codes can be confused; prioritize deterministic identifier matching and representative independent evaluation. Production requires incremental indexing, support-platform integration, authentication, authorization, tenant isolation, monitoring and feedback. Consider persistent vector indexing and scalable APIs only when justified by measurements. Cross-platform deployment remains unverified.
Planning assumptions: up to 100,000 historical tickets, 750 incoming/day at fivefold growth, English, p95 search target below one second; validate with customer. Pilot metrics: handling time, consistency, first-contact resolution and incorrect resolution usage. Illustrative savings: 7.5 agent-hours/day if 30% of 150 tickets save 10 minutes each; not observed ROI.

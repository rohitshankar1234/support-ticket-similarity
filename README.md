# Solari Support Ticket Similarity Assistant

## Overview

An AI-assisted support ticket discovery application that helps customer support agents identify relevant historical tickets and review their resolutions.

The application combines traditional information retrieval techniques with pretrained semantic embeddings. It operates locally without requiring a paid LLM API or custom model training.

## Business Objectives

- Reduce repetitive troubleshooting.
- Improve consistency across customer support agents.
- Reuse historical troubleshooting knowledge.
- Identify related incidents despite differences in vocabulary.
- Avoid presenting weak historical matches as recommended fixes.

## Features

- Keyword-based retrieval using TF-IDF.
- Lexical retrieval using BM25.
- Semantic retrieval using Sentence Transformers.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Configurable retrieval strategy and result count.
- Relevance-based classification and progressive disclosure of historical resolutions.
- Interactive Streamlit application.
- Comparative benchmarking and threshold sensitivity analysis.
- Automated unit tests.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| User interface | Streamlit |
| Lexical retrieval | Scikit-learn, rank-bm25 |
| Semantic retrieval | Sentence Transformers |
| Embedding model | all-MiniLM-L6-v2 |
| Model runtime | PyTorch, CPU |
| Numerical processing | NumPy |
| Data storage | JSON |
| Testing | pytest |

## Architecture

The application separates the presentation layer, search orchestration, retrieval strategies, relevance policy and historical ticket data.

Historical indexes and document embeddings are constructed during initialization and reused across searches.

Semantic retrieval is the default strategy based on the observed challenge dataset results.

## Installation

Python 3.14.5 was used for local development and testing on macOS. Other Python versions and operating systems require compatibility verification.

Clone the repository:

```bash
git clone https://github.com/rohitshankar1234/support-ticket-similarity.git
cd support-ticket-similarity
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

The pretrained embedding model is downloaded from Hugging Face during initial execution. Subsequent executions can reuse the locally cached model.

## Running the Application

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in a browser.

1. Select an example ticket or enter a custom subject and description.
2. Select the retrieval algorithm.
3. Select the number of historical matches.
4. Click Find similar tickets.
5. Review historical tickets, similarity scores and available resolutions.

Historical resolutions must be validated by a support agent before application.

## Relevance Policy

| Semantic similarity | Classification | Behavior |
|---|---|---|
| >= 0.80 | Strong match | Display historical resolution for review |
| >= 0.45 and < 0.80 | Related match | Resolution available through explicit review |
| < 0.45 | Insufficient match | Withhold historical resolution |

These thresholds are provisional heuristics, not calibrated probabilities of resolution correctness.

## Running the Evaluation

Execute the original keyword baseline:

```bash
python baseline.py
```

Compare retrieval strategies:

```bash
python evaluate.py
```

Execute the development benchmark:

```bash
python benchmark.py
```

Execute the challenge benchmark:

```bash
python benchmark.py --queries evaluation/challenge_tickets.json --labels evaluation/challenge_ground_truth.json --output evaluation/challenge_results.json
```

Execute threshold sensitivity analysis:

```bash
python calibrate.py
```

Benchmark results are stored in the evaluation directory.

## Evaluation Results

The prototype was evaluated using 40 historical tickets, four supplied incoming tickets and ten additional synthetic challenge queries.

Challenge dataset results, calculated over seven queries with relevant historical tickets:

| Algorithm | Hit@1 | Hit@3 | MRR@3 | p95 latency |
|---|---:|---:|---:|---:|
| TF-IDF | 71.43% | 85.71% | 0.7857 | 0.280 ms |
| BM25 | 71.43% | 85.71% | 0.7857 | 0.091 ms |
| Semantic | 85.71% | 100% | 0.9286 | 2.546 ms |
| Hybrid | 85.71% | 100% | 0.9048 | 2.619 ms |

Latency measurements represent local, warmed retrieval operations and exclude model initialization, index construction, network communication and UI rendering.

The small synthetic dataset does not establish production-scale accuracy or performance.

## Running Automated Tests

```bash
python -m pytest tests -v
```

The test suite covers:

- Relevance policy boundaries and invalid configurations.
- Retrieval behavior and ranking.
- Reciprocal Rank Fusion.
- Evaluation metric calculations.
- Search service behavior.
- Resolution withholding.
- Avoidance of redundant semantic inference.

## Limitations

- Evaluation is based on a small historical dataset.
- Challenge queries and relevance labels are synthetic and manually defined.
- The embedding model can confuse similar symptoms with different root causes.
- Exact technical identifiers, such as HTTP status codes, require stronger deterministic matching.
- Similarity thresholds require further validation using representative customer data.
- Historical indexes are maintained in memory.
- Authentication, authorization, tenant isolation and production monitoring are outside the prototype scope.
- Cross-platform deployment has not yet been verified.

## Future Enhancements

- Integration with existing customer support platforms.
- Incremental historical ticket indexing.
- Metadata filtering and exact technical identifier matching.
- Persistent vector indexing for larger datasets.
- Agent feedback and relevance evaluation.
- Enterprise security and observability.
- Optional grounded resolution summarization.

## Responsible Use

The application is a decision-support tool, not an autonomous troubleshooting system. Historical resolutions provide context and must not be treated as guaranteed fixes.
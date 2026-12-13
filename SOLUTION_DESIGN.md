# Solution Design — Support Ticket Similarity Assistant

## 1. Problem Statement

Solari Analytics receives approximately 150 new customer support tickets per day. Support agents repeatedly investigate previously encountered problems, resulting in duplicated effort and inconsistent troubleshooting.

The proposed solution retrieves relevant historical support tickets and their recorded resolutions, allowing agents to reuse existing knowledge while retaining responsibility for diagnosis and resolution.

The objective is to improve support productivity and consistency without introducing unnecessary operational complexity.

## 2. Assumptions and Design Constraints

The following assumptions are provisional and require customer validation.

| Area | Assumption |
|---|---|
| Historical volume | Up to 100,000 resolved tickets as an initial production planning scenario |
| Growth | Potential fivefold increase to 750 incoming tickets per day |
| Similarity | Combination of symptoms, affected functionality and technical terminology |
| Latency | Proposed p95 search target below one second |
| Language | Primarily English |
| Data quality | Historical tickets contain meaningful descriptions and resolution notes |
| Decision authority | Support agents validate historical resolutions |
| Cost | Minimize infrastructure and external AI service dependencies |

The prototype prioritizes a working, measurable solution within the take-home exercise's time constraints.

## 3. Solution Architecture

```mermaid
flowchart TD
    A[Support Agent] --> B[Streamlit UI]
    B --> C[Agent Search Service]
    C --> D[Retrieval Strategy]
    D --> E[TF-IDF]
    D --> F[BM25]
    D --> G[Semantic Retrieval]
    D --> H[Hybrid RRF]
    I[Historical Tickets] --> J[Initialization and Indexing]
    J --> E
    J --> F
    J --> G
    C --> K[Relevance Policy]
    K --> L[Ranked Historical Tickets]
    L --> B
```

The architecture separates presentation, retrieval, orchestration and business relevance decisions.

Historical ticket subjects and descriptions are indexed during initialization. Resolution notes are retained for presentation rather than included in the searchable text.

The semantic retriever uses a pretrained all-MiniLM-L6-v2 model to generate normalized 384-dimensional embeddings. Incoming ticket embeddings are compared against historical embeddings using cosine similarity.

The retrieval components follow a common search contract inspired by the Strategy pattern. Dependency injection enables independent testing and comparison of retrieval implementations.

Streamlit resource caching avoids repeated model loading and historical index construction during UI interactions.

## 4. Architecture Decisions and Trade-offs

Four retrieval approaches were implemented and compared.

- TF-IDF provides a simple, interpretable statistical baseline.
- BM25 improves lexical ranking through term-frequency saturation and document-length normalization.
- Semantic retrieval identifies related incidents expressed using different vocabulary.
- Hybrid retrieval combines lexical and semantic rankings using Reciprocal Rank Fusion.

On the ten-query synthetic challenge dataset, semantic retrieval achieved 100% Hit@3 and an MRR@3 of 0.9286 across seven queries with relevant historical matches. Hybrid retrieval achieved the same Hit@3 but a slightly lower MRR@3 of 0.9048.

Semantic retrieval was therefore selected as the provisional default. Hybrid and lexical approaches remain available for comparison and future evaluation.

A pretrained embedding model was selected instead of custom training because the available dataset is too small to justify training a domain-specific model.

Generative AI was not introduced because the immediate requirement is historical knowledge retrieval. Returning existing resolution notes avoids additional generation latency, API costs and generated-answer hallucination risks.

An in-memory index was selected for the prototype. Persistent vector infrastructure would introduce unnecessary complexity for 40 historical tickets.

## 5. Relevance and Risk Management

Retrieval ranking and resolution presentation are treated as separate concerns.

Threshold sensitivity analysis demonstrated that maximizing F1 does not necessarily minimize incorrect resolution presentation. A threshold of 0.50 achieved an F1 of 0.80 but produced two false-positive candidate presentations on the challenge dataset.

The analysis also identified overlapping similarity scores between applicable and non-applicable historical resolutions. Therefore, cosine similarity alone cannot establish root-cause equivalence.

The prototype uses three provisional relevance categories:

- Strong match: historical resolution displayed for agent validation.
- Related match: historical resolution available through explicit review with a warning.
- Insufficient match: historical resolution withheld.

The revised progressive-disclosure policy has not yet been independently validated. Similarity scores are not probabilities of resolution correctness.

## 6. Evaluation and Business Value

The prototype was evaluated against 40 historical tickets, four supplied incoming queries and ten synthetic challenge queries.

Semantic retrieval improved challenge Hit@3 from 85.71% for lexical retrieval to 100%, with a measured local retrieval p95 latency of approximately 2.55 milliseconds.

These measurements exclude initialization and UI overhead and cannot be extrapolated directly to production workloads.

Business success should be evaluated through a controlled support-agent pilot measuring average handling time, resolution consistency, first-contact resolution, recommendation usefulness and incorrect historical resolution usage.

For illustration, if 30% of 150 daily tickets benefit from ten minutes of reduced troubleshooting, the potential saving is 7.5 agent-hours per day. This is a business hypothesis requiring pilot validation, not an observed saving.

## 7. Production Evolution

The next phase would validate the solution using representative historical tickets and independently reviewed relevance labels.

Production evolution would include integration with the existing support platform, incremental indexing, deterministic technical identifier matching, authentication, role-based access, tenant isolation, monitoring and agent feedback.

A persistent vector index and horizontally scalable API service would be introduced only when justified by measured volume, latency and concurrency requirements.

The recommended approach is to establish measurable business value before expanding infrastructure or introducing generative AI.
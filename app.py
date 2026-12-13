
from pathlib import Path
from time import perf_counter

import streamlit as st

from src.ticket_utils import load_tickets

from src.retrievers.tfidf import TfidfRetriever
from src.retrievers.bm25 import BM25Retriever
from src.retrievers.semantic import SemanticRetriever
from src.retrievers.hybrid import HybridRetriever

from src.relevance import RelevancePolicy
from src.agent_search_service import AgentSearchService


BASE_DIR = Path(__file__).resolve().parent


st.set_page_config(
    page_title="Solari Support Assistant",
    page_icon="🔎",
    layout="wide"
)


@st.cache_resource
def initialize_service():

    historical = load_tickets(
        BASE_DIR / "data" / "tickets.json"
    )

    tfidf = TfidfRetriever(historical)

    bm25 = BM25Retriever(historical)

    semantic = SemanticRetriever(historical)

    hybrid = HybridRetriever(
        [bm25, semantic]
    )

    retrievers = {
        "Semantic": semantic,
        "BM25": bm25,
        "TF-IDF": tfidf,
        "Hybrid": hybrid
    }

    policy = RelevancePolicy(
        strong_threshold=0.80,
        related_threshold=0.45
    )

    service = AgentSearchService(
        retrievers,
        semantic,
        policy
    )

    return service, len(historical)


st.title("Solari Support Assistant")

st.caption(
    "AI-assisted historical ticket discovery "
    "and troubleshooting support"
)


with st.spinner("Initializing search service..."):

    service, historical_count = initialize_service()


with st.sidebar:

    st.header("Search configuration")

    algorithm = st.selectbox(
        "Retrieval algorithm",
        ["Semantic", "BM25", "TF-IDF", "Hybrid"]
    )

    top_k = st.slider(
        "Number of historical matches",
        min_value=1,
        max_value=5,
        value=3
    )

    st.divider()

    st.metric(
        "Historical tickets",
        historical_count
    )

    st.markdown("**Embedding model**")

    st.caption("all-MiniLM-L6-v2")

    st.markdown("**Relevance policy**")

    st.caption("Strong match: >= 0.80")
    st.caption("Related match: >= 0.45")
    st.caption("Insufficient match: < 0.45")

    st.info(
        "Similarity scores are not "
        "probabilities of resolution correctness."
    )


examples = load_tickets(
    BASE_DIR / "data" / "new_tickets.json"
)

challenge_examples = load_tickets(
    BASE_DIR / "evaluation" /
    "challenge_tickets.json"
)

example_lookup = {
    "Custom ticket": None
}

for ticket in examples + challenge_examples:

    label = (
        ticket["ticket_id"] + " — " +
        ticket["subject"]
    )

    example_lookup[label] = ticket


def load_example():

    ticket = example_lookup[
        st.session_state.selected_example
    ]

    st.session_state.ticket_subject = (
        ticket["subject"] if ticket else ""
    )

    st.session_state.ticket_description = (
        ticket["description"] if ticket else ""
    )

    st.session_state.pop("search_results", None)


st.selectbox(
    "Load an example ticket",
    list(example_lookup.keys()),
    key="selected_example",
    on_change=load_example
)


with st.form("ticket_search"):

    subject = st.text_input(
        "Ticket subject",
        key="ticket_subject"
    )

    description = st.text_area(
        "Ticket description",
        height=140,
        key="ticket_description"
    )

    submitted = st.form_submit_button(
        "Find similar tickets",
        type="primary"
    )


if submitted:

    query = f"{subject} {description}".strip()

    if not query:

        st.session_state.pop(
            "search_results", None
        )

        st.warning(
            "Enter a subject or description."
        )

    else:

        start = perf_counter()

        results = service.search(
            query=query,
            algorithm=algorithm,
            top_k=top_k
        )

        latency = (
            perf_counter() - start
        ) * 1000

        st.session_state.search_results = {
            "results": results,
            "latency": latency,
            "algorithm": algorithm,
            "subject": subject,
            "description": description
        }


if "search_results" in st.session_state:

    search = st.session_state.search_results

    results = search["results"]

    strong_count = sum(
        r["match_status"] == "STRONG_MATCH"
        for r in results
    )

    related_count = sum(
        r["match_status"] == "RELATED_MATCH"
        for r in results
    )

    st.divider()

    st.subheader("Search results")

    st.caption(
        f"Algorithm: {search['algorithm']} | "
        f"Query: {search['subject']}"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Retrieved tickets",
        len(results)
    )

    col2.metric(
        "Strong matches",
        strong_count
    )

    col3.metric(
        "Related matches",
        related_count
    )

    col4.metric(
        "Search latency",
        f"{search['latency']:.2f} ms"
    )

    if not strong_count:

        st.warning(
            "No strong historical resolution found. "
            "Agent investigation is required."
        )

    if not results:

        st.info(
            "No historical candidates retrieved."
        )

    for result in results:

        with st.container(border=True):

            st.subheader(
                f"{result['rank']}. "
                f"{result['ticket_id']} — "
                f"{result['subject']}"
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Category",
                result["category"]
            )

            col2.metric(
                "Ranking score",
                f"{result['ranking_score']:.4f}"
            )

            col3.metric(
                "Semantic similarity",
                f"{result['semantic_score']:.4f}"
            )

            st.write(result["description"])

            status = result["match_status"]

            if status == "STRONG_MATCH":

                st.success(
                    "Strong historical match"
                )

                st.markdown(
                    "**Historical resolution**"
                )

                st.write(result["resolution"])

                st.caption(
                    "Validate the root cause before "
                    "applying this resolution."
                )

            elif status == "RELATED_MATCH":

                st.warning(
                    "Related ticket — root cause "
                    "may be different."
                )

                with st.expander(
                    "Review historical resolution"
                ):

                    st.warning(
                        "Historical context only. "
                        "Not a recommended fix."
                    )

                    st.write(result["resolution"])

            else:

                st.info(
                    "Insufficient relevance. "
                    "Historical resolution withheld."
                )


st.divider()

st.caption(
    "Decision-support prototype | "
    "Local semantic inference | "
    "Human validation required"
)

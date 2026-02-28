"""
LangGraph RAG pipeline — the central architectural artifact.

State machine with 7 nodes and conditional edges:

    expand_query → retrieve → rerank → build_context → generate
                                                       ↓
                                               enforce_citation
                                              /                 \\
                                   citation PASS           citation FAIL
                                        ↓                        ↓
                               format_response          decline_response
                                        ↓                        ↓
                                       END                      END

Why LangGraph over a plain function chain:
  - Stateful: the RAGState dict flows through all nodes with type safety
  - Conditional edges: clean branching for citation pass/fail
  - Observable: each node's inputs/outputs can be traced independently
  - Extensible: add query routing (Basel vs PSD2 subgraph) without restructuring

Usage:
    graph = build_rag_graph(settings)
    result = graph.invoke({"question": "What is the minimum CET1 ratio?"})
"""

import yaml
from langgraph.graph import END, StateGraph
from loguru import logger

from src.embeddings.bm25_index import BM25Index
from src.embeddings.chroma_store import ChromaStore
from src.embeddings.encoder import Encoder
from src.generation.answer_generator import AnswerGenerator
from src.generation.citation_enforcer import CitationEnforcer
from src.generation.llm_client import LLMClient
from src.generation.prompt_loader import PromptLoader
from src.pipeline.nodes import (
    make_build_context_node,
    make_decline_response_node,
    make_expand_query_node,
    make_format_response_node,
    make_generate_node,
    make_rerank_node,
    make_retrieve_node,
)
from src.pipeline.state import RAGState
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.vector_retriever import VectorRetriever


def _citation_router(state: RAGState) -> str:
    """Conditional edge: route based on citation enforcement result."""
    return "format_response" if state.get("citation_passed") else "decline_response"


def build_rag_graph(settings: dict):
    """
    Build and compile the full RAG LangGraph pipeline.

    All components are instantiated here and injected into node closures.
    Call this once at startup and reuse the compiled graph for all requests.

    Args:
        settings: Loaded config/settings.yaml as dict.

    Returns:
        Compiled LangGraph (callable with .invoke(state_dict))
    """
    logger.info("Building RAG graph...")

    # ── Instantiate all components ────────────────────────────────────────────
    encoder = Encoder(settings)
    chroma = ChromaStore(settings)
    bm25 = BM25Index(settings)
    bm25.load()  # Load pre-built index from disk

    vector_retriever = VectorRetriever(chroma, encoder, settings)
    bm25_retriever = BM25Retriever(bm25, chroma, settings)
    hybrid_retriever = HybridRetriever(vector_retriever, bm25_retriever, settings)
    reranker = CrossEncoderReranker(settings)

    llm_client = LLMClient(settings)
    prompt_loader = PromptLoader(settings)
    citation_enforcer = CitationEnforcer(llm_client, prompt_loader, settings)
    answer_generator = AnswerGenerator(llm_client, prompt_loader, citation_enforcer, settings)

    # ── Build node functions ───────────────────────────────────────────────────
    expand_query_fn = make_expand_query_node(llm_client, prompt_loader, settings)
    retrieve_fn = make_retrieve_node(hybrid_retriever)
    rerank_fn = make_rerank_node(reranker)
    build_context_fn = make_build_context_node()
    generate_fn = make_generate_node(answer_generator)
    format_fn = make_format_response_node(settings)
    decline_fn = make_decline_response_node(settings)

    # ── Assemble LangGraph ────────────────────────────────────────────────────
    graph = StateGraph(RAGState)

    graph.add_node("expand_query", expand_query_fn)
    graph.add_node("retrieve", retrieve_fn)
    graph.add_node("rerank", rerank_fn)
    graph.add_node("build_context", build_context_fn)
    graph.add_node("generate", generate_fn)
    graph.add_node("format_response", format_fn)
    graph.add_node("decline_response", decline_fn)

    # Linear edges
    graph.set_entry_point("expand_query")
    graph.add_edge("expand_query", "retrieve")
    graph.add_edge("retrieve", "rerank")
    graph.add_edge("rerank", "build_context")
    graph.add_edge("build_context", "generate")

    # Conditional edge: citation pass → format, citation fail → decline
    graph.add_conditional_edges(
        "generate",
        _citation_router,
        {
            "format_response": "format_response",
            "decline_response": "decline_response",
        },
    )

    graph.add_edge("format_response", END)
    graph.add_edge("decline_response", END)

    compiled = graph.compile()
    logger.success("RAG graph compiled successfully")
    return compiled


def load_settings(path: str = "config/settings.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ── Singleton graph instance ──────────────────────────────────────────────────
# Built once at module import time when used via API.
# Tests and scripts that need a fresh graph should call build_rag_graph() directly.

_graph_instance = None


def get_graph():
    """Get or build the singleton RAG graph. Call this from API routes."""
    global _graph_instance
    if _graph_instance is None:
        settings = load_settings()
        _graph_instance = build_rag_graph(settings)
    return _graph_instance

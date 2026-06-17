"""LangGraph reimplementation of the notebook agent.

Usage:
    from rag.agent_graph import build_graph

    run_graph = build_graph(retriever, df)
    answer, history = run_graph("¿Películas de Godard?")
    answer, history = run_graph("¿Y cuántas hay de los 60?", history=history)
"""

from __future__ import annotations

import pandas as pd
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from rag.retriever import Retriever

SYSTEM = """Eres un asistente experto en dos áreas:

1. scikit-learn: puedes buscar en la documentación de sklearn para responder preguntas de ML.
2. Películas: tienes acceso a la lista "1000 Essential Films" de Jonathan Rosenbaum.
   La lista incluye título, director, año, rating de IMDb, duración y si la película ya fue vista.

Para preguntas de sklearn: busca siempre en la documentación antes de responder.
Para preguntas de películas: usa las tools disponibles para consultar la lista.

Responde siempre en español y de forma concisa."""


def build_graph(
    retriever: Retriever,
    df: pd.DataFrame,
    model: str = "qwen2.5:7b",
    base_url: str = "http://localhost:11434/v1",
    api_key: str = "ollama",
) -> callable:
    """Build the LangGraph agent and return a run_graph(question, history) callable."""
    lc_llm = ChatOpenAI(base_url=base_url, api_key=api_key, model=model, temperature=0)

    # ── Tools decorated with @tool for LangGraph recognition ────────────

    @tool
    def search_docs(query: str, k: int = 4) -> str:
        """Search sklearn documentation for information on a topic."""
        results = retriever.retrieve(query, k=k)
        return "\n\n---\n\n".join(
            f"[{r['source']}]\n{r['chunk']}"
            for r in results
        )

    @tool
    def compare_algorithms(algo1: str, algo2: str, k: int = 3) -> str:
        """Retrieve and combine sklearn documentation for two algorithms to compare them."""
        def _ctx(query: str) -> str:
            results = retriever.retrieve(query, k=k)
            return "\n\n---\n\n".join(f"[{r['source']}]\n{r['chunk']}" for r in results)

        return (
            f"=== Documentación sobre: {algo1} ===\n\n{_ctx(algo1)}\n\n"
            f"=== Documentación sobre: {algo2} ===\n\n{_ctx(algo2)}"
        )

    @tool
    def search_movies(query: str) -> str:
        """Filter Rosenbaum films list by title or director matching the query."""
        q = query.lower()
        mask = (
            df["Title"].astype(str).str.lower().str.contains(q, na=False)
            | df["Directors"].astype(str).str.lower().str.contains(q, na=False)
        )
        hits = df[mask][["Title", "Directors", "Year", "IMDb Rating"]]
        if hits.empty:
            return f"Sin resultados para {query!r}."
        return f"{len(hits)} resultado(s):\n{hits.head(10).to_string(index=False)}"

    @tool
    def get_top_movies(n: int = 10, by: str = "IMDb Rating") -> str:
        """Return top n movies by column value (default: IMDb Rating)."""
        if by not in df.columns:
            return f"Columna {by!r} no existe. Disponibles: {list(df.columns)}"
        show = [c for c in ["Title", "Directors", "Year", by] if c in df.columns]
        top = df.dropna(subset=[by]).sort_values(by, ascending=False).head(n)[show]
        return f"Top {n} por {by!r}:\n{top.to_string(index=False)}"

    @tool
    def get_unwatched_recommendations(n: int = 10, min_rating: float = 7.5) -> str:
        """Recommend unwatched Rosenbaum films, sorted by rating."""
        unwatched = df[df["Vistas"].isna() & (df["IMDb Rating"] >= min_rating)]
        top = (
            unwatched.sort_values("IMDb Rating", ascending=False)
            .head(n)[["Title", "Directors", "Year", "IMDb Rating"]]
        )
        if top.empty:
            return f"Sin películas sin ver con rating >= {min_rating}."
        return f"Top {n} sin ver (rating >= {min_rating}):\n{top.to_string(index=False)}"

    @tool
    def search_by_year_range(from_year: int, to_year: int) -> str:
        """Filter Rosenbaum films between two years (inclusive)."""
        mask = (df["Year"] >= from_year) & (df["Year"] <= to_year)
        hits = df[mask][["Title", "Directors", "Year", "IMDb Rating"]].sort_values("Year")
        if hits.empty:
            return f"Sin películas entre {from_year} y {to_year}."
        return (
            f"{len(hits)} películas entre {from_year} y {to_year}:\n"
            f"{hits.head(15).to_string(index=False)}"
        )

    @tool
    def movie_stats(column: str = "IMDb Rating") -> str:
        """Return statistics for a column in Rosenbaum list (default: IMDb Rating)."""
        if column not in df.columns:
            return f"Columna {column!r} no existe. Disponibles: {list(df.columns)}"
        s = df[column].dropna()
        if pd.api.types.is_numeric_dtype(s):
            top5 = ", ".join(str(v) for v in sorted(s, reverse=True)[:5])
            return (
                f"Estadísticas de {column!r}:\n"
                f"  count : {len(s)}\n"
                f"  mean  : {s.mean():.2f}\n"
                f"  min   : {s.min()}\n"
                f"  max   : {s.max()}\n"
                f"  top 5 : {top5}"
            )
        lines = [f"Valores más frecuentes en {column!r}:"]
        for val, cnt in s.value_counts().head(5).items():
            lines.append(f"  {val}: {cnt}")
        return "\n".join(lines)

    # ── Graph ─────────────────────────────────────────────────────────────────

    tools = [
        search_docs,
        compare_algorithms,
        search_movies,
        get_top_movies,
        get_unwatched_recommendations,
        search_by_year_range,
        movie_stats,
    ]
    llm_with_tools = lc_llm.bind_tools(tools)
    tool_node = ToolNode(tools)

    def llm_node(state: MessagesState) -> dict:
        messages = [SystemMessage(SYSTEM)] + state["messages"]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    def should_continue(state: MessagesState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tool_node"
        return END

    graph = StateGraph(MessagesState)
    graph.add_node("llm_node", llm_node)
    graph.add_node("tool_node", tool_node)
    graph.set_entry_point("llm_node")
    graph.add_conditional_edges("llm_node", should_continue)
    graph.add_edge("tool_node", "llm_node")
    app = graph.compile()

    # ── Public interface — same contract as run_chat ────────────────────────

    def _to_lc(msgs: list[dict]) -> list:
        result = []
        for m in msgs:
            if m["role"] == "user":
                result.append(HumanMessage(m["content"]))
            elif m["role"] == "assistant":
                result.append(AIMessage(m["content"]))
        return result

    def run_graph(question: str, history: list | None = None) -> tuple[str, list]:
        history = history or []
        result = app.invoke({"messages": _to_lc(history) + [HumanMessage(question)]})
        answer = result["messages"][-1].content
        updated = history + [
            {"role": "user",      "content": question},
            {"role": "assistant", "content": answer},
        ]
        return answer, updated

    return run_graph

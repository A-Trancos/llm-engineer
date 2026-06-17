-"""Retrieval over a ChromaDB collection using SentenceTransformer embeddings."""

from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


DEFAULT_CHROMA_DIR = Path(__file__).parents[2] / "data" / "chroma"
DEFAULT_COLLECTION = "sklearn_docs"
DEFAULT_MODEL      = "paraphrase-multilingual-mpnet-base-v2"


class Retriever:
    def __init__(
        self,
        chroma_dir: Path = DEFAULT_CHROMA_DIR,
        collection_name: str = DEFAULT_COLLECTION,
        embedding_model: str = DEFAULT_MODEL,
    ):
        self.embedder   = SentenceTransformer(embedding_model, device="cpu")
        client          = chromadb.PersistentClient(path=str(chroma_dir))
        self.collection = client.get_collection(collection_name)

    def retrieve(self, query: str, k: int = 4, source_filter: str | None = None) -> list[dict]:
        embedding = self.embedder.encode([query]).tolist()
        where     = {"source": source_filter} if source_filter else None
        results   = self.collection.query(
            query_embeddings=embedding,
            n_results=k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        return [
            {
                "chunk":      chunk,
                "source":     meta["source"],
                "chunk_id":   meta["chunk_id"],
                "similarity": 1 - dist,
            }
            for chunk, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )
        ]

    @property
    def count(self) -> int:
        return self.collection.count()

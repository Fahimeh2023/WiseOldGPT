"""
═══════════════════════════════════════════════════════════════════════════════
VECTOR STORE — Long-Term Semantic Memory
═══════════════════════════════════════════════════════════════════════════════

WHY VECTOR DATABASES FOR MEMORY:
  Traditional databases store data as rows/columns and search with exact match.
  "Did the child say 'sad' before?" → SQL can answer this.

  But what about: "Did the child express something similar to current loneliness?"
  That requires SEMANTIC SEARCH — finding similar MEANING, not exact words.

  A vector database stores data as embeddings (dense numerical vectors that
  capture semantic meaning). Search finds vectors that are closest in
  geometric space, meaning they have similar meaning.

HOW EMBEDDINGS WORK:
  Text → Embedding Model → [0.231, -0.847, 0.112, ..., 0.445]  (1536 numbers)
  "I miss my friend" → similar vector to "My best friend moved away"
  These two sentences have different words but similar meaning, so their
  vectors are close in 1536-dimensional space.

CHROMADB:
  ChromaDB is an open-source vector database that runs embedded (no server
  needed for local dev) or as a server for production.
  - Local: chromadb.Client() — data stored in ./chroma_db directory
  - Server: chromadb.HttpClient(host="localhost", port=8000)
  - Cloud: Pinecone, Weaviate, or ChromaDB Cloud for production scale

WHAT WE STORE:
  Each entry is a conversation turn:
  "Child said: I'm so sad my grandma is sick. Emotion: sad. 
   Bot said: I'm so sorry to hear that. It's really hard..."

  When the child next says "I'm worried about someone I love", the vector
  search finds this entry and the bot can reference it naturally.

METADATA FILTERING:
  ChromaDB supports filtering by metadata (child_id, emotion, date).
  This ensures we only retrieve memories for the correct child:
  collection.query(query_texts=[...], where={"child_id": "sam_8"})
═══════════════════════════════════════════════════════════════════════════════
"""

import os
import json
import structlog
from typing import List, Dict, Optional
from datetime import datetime
import chromadb
from chromadb.config import Settings

log = structlog.get_logger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# VECTOR STORE WRAPPER
# ─────────────────────────────────────────────────────────────────────────────

class WiseGPTVectorStore:
    """
    Manages long-term semantic memory for children.

    COLLECTION STRATEGY:
    We use ONE collection for all children, with metadata filtering by child_id.
    Alternative would be one collection per child, but that's harder to manage
    at scale (imagine 10,000 children × 1 collection each).

    EMBEDDING FUNCTION:
    ChromaDB can use its default all-MiniLM-L6-v2 model (384 dimensions,
    fast, runs locally) or OpenAI text-embedding-3-small (1536 dims, better
    semantic understanding, costs ~$0.02 per 1M tokens).

    For a school chatbot, the local model is good enough.
    """

    COLLECTION_NAME = "wisegpt_memories"

    def __init__(self, persist_dir: str = "./chroma_db"):
        """
        Initialize ChromaDB with persistent storage.
        Data survives server restarts.
        """
        self.persist_dir = persist_dir
        os.makedirs(persist_dir, exist_ok=True)

        # Initialize ChromaDB client with persistence
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(
                anonymized_telemetry=False,  # Don't send usage data
            )
        )

        # Get or create the memories collection
        # The embedding function converts text → vector automatically
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            # Default embedding: all-MiniLM-L6-v2 (fast, local, free)
            # For better quality: use OpenAI embeddings (see below)
            metadata={
                "hnsw:space": "cosine",  # Cosine similarity for text
                "description": "WiseOldGPT conversation memories",
            }
        )

        log.info("vector_store_initialized",
                persist_dir=persist_dir,
                collection=self.COLLECTION_NAME,
                existing_docs=self.collection.count())

    def add(
        self,
        text: str,
        child_id: str,
        session_id: str,
        timestamp: str,
        emotion: str,
        metadata: Optional[Dict] = None,
    ) -> None:
        """
        Add a conversation turn to the vector store.

        ChromaDB requires a unique ID for each document.
        We use session_id + timestamp to ensure uniqueness.
        """
        doc_id = f"{child_id}_{session_id}_{timestamp}".replace(":", "-")

        doc_metadata = {
            "child_id": child_id,
            "session_id": session_id,
            "timestamp": timestamp,
            "emotion": emotion,
            "turn_date": timestamp[:10],  # YYYY-MM-DD for date filtering
        }
        if metadata:
            doc_metadata.update(metadata)

        try:
            self.collection.add(
                documents=[text],
                metadatas=[doc_metadata],
                ids=[doc_id],
            )
            log.debug("memory_added", child_id=child_id, doc_id=doc_id)
        except Exception as e:
            # ID already exists — update instead
            if "already exists" in str(e).lower():
                self.collection.update(
                    documents=[text],
                    metadatas=[doc_metadata],
                    ids=[doc_id],
                )
            else:
                log.error("memory_add_failed", error=str(e), child_id=child_id)

    def search(
        self,
        query: str,
        child_id: str,
        n_results: int = 3,
        emotion_filter: Optional[str] = None,
        days_back: int = 90,
    ) -> Dict:
        """
        Semantic search for relevant past conversations.

        HOW THE QUERY WORKS:
        1. Convert query text to embedding (same embedding model as storage)
        2. Find the n_results closest embeddings in the collection
        3. Filter by child_id and optional emotion
        4. Return the original text documents

        FILTERING:
        ChromaDB's $where clause filters by metadata BEFORE doing
        vector search. This ensures we never mix up different children's
        memories, and we can optionally filter by emotion.

        Returns:
            {
                "documents": ["Child said: ...", "Child said: ..."],
                "distances": [0.12, 0.34],  # Lower = more similar
                "metadatas": [{"emotion": "sad", ...}, ...]
            }
        """
        if self.collection.count() == 0:
            return {"documents": [], "distances": [], "metadatas": []}

        # Build filter
        where_clause = {"child_id": child_id}
        if emotion_filter:
            where_clause["emotion"] = emotion_filter

        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=min(n_results, self.collection.count()),
                where=where_clause,
                include=["documents", "distances", "metadatas"],
            )

            # Flatten results (ChromaDB returns lists-of-lists for batch queries)
            documents = results["documents"][0] if results["documents"] else []
            distances = results["distances"][0] if results["distances"] else []
            metadatas = results["metadatas"][0] if results["metadatas"] else []

            # Filter by distance threshold (don't return irrelevant memories)
            # Cosine distance: 0 = identical, 2 = opposite. 0.8 is a good threshold.
            filtered = [
                (doc, dist, meta)
                for doc, dist, meta in zip(documents, distances, metadatas)
                if dist < 0.8  # Only return reasonably similar memories
            ]

            log.info("memory_search",
                    child_id=child_id,
                    query_preview=query[:50],
                    results_found=len(filtered))

            return {
                "documents": [f[0] for f in filtered],
                "distances": [f[1] for f in filtered],
                "metadatas": [f[2] for f in filtered],
            }

        except Exception as e:
            log.error("memory_search_failed", error=str(e))
            return {"documents": [], "distances": [], "metadatas": []}

    def get_emotion_history(
        self,
        child_id: str,
        days_back: int = 7
    ) -> Dict[str, int]:
        """
        Get a summary of the child's emotional state over the last N days.
        Used to build the emotion trend for the parent dashboard.
        """
        try:
            # ChromaDB doesn't support LIKE queries, so we get all for the child
            # and filter in Python (acceptable for small collections per child)
            results = self.collection.get(
                where={"child_id": child_id},
                include=["metadatas"],
            )

            if not results["metadatas"]:
                return {}

            from datetime import timedelta
            cutoff = (datetime.utcnow() - timedelta(days=days_back)).date()

            emotion_counts: Dict[str, int] = {}
            for meta in results["metadatas"]:
                try:
                    turn_date = datetime.strptime(meta["turn_date"], "%Y-%m-%d").date()
                    if turn_date >= cutoff:
                        emotion = meta.get("emotion", "neutral")
                        emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
                except (ValueError, KeyError):
                    pass

            return emotion_counts

        except Exception as e:
            log.error("emotion_history_failed", error=str(e))
            return {}

    def delete_child_memories(self, child_id: str) -> int:
        """
        Delete all memories for a child (GDPR right to erasure).
        Returns the number of deleted documents.
        """
        try:
            results = self.collection.get(where={"child_id": child_id})
            if results["ids"]:
                self.collection.delete(ids=results["ids"])
                log.info("memories_deleted",
                        child_id=child_id,
                        count=len(results["ids"]))
                return len(results["ids"])
        except Exception as e:
            log.error("memory_delete_failed", error=str(e))
        return 0

    def stats(self) -> Dict:
        """Get collection statistics (for monitoring)."""
        return {
            "total_documents": self.collection.count(),
            "collection_name": self.COLLECTION_NAME,
            "persist_dir": self.persist_dir,
        }


# ─────────────────────────────────────────────────────────────────────────────
# SINGLETON
# ─────────────────────────────────────────────────────────────────────────────

_vector_store: Optional[WiseGPTVectorStore] = None

def get_vector_store() -> WiseGPTVectorStore:
    global _vector_store
    if _vector_store is None:
        persist_dir = os.environ.get("CHROMA_PERSIST_DIR", "./chroma_db")
        _vector_store = WiseGPTVectorStore(persist_dir=persist_dir)
    return _vector_store

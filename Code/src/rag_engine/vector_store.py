"""
============================================================
Adaptive Phishing Simulator - RAG Vector Store
============================================================
Sets up ChromaDB with two collections:
  1. legitimate_context - Enron-style corporate email tone
  2. threat_logic       - Phishing attack patterns

Uses HuggingFace Sentence Transformers (all-MiniLM-L6-v2) for
embedding generation.

Usage:
    from src.rag_engine.vector_store import VectorStore
    vs = VectorStore()
    vs.build_from_data("data/processed/enron_clean.json",
                       "data/processed/phish_clean.json")
    results = vs.retrieve("threat_logic", "authority scarcity", k=3)
"""

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.config import EMBEDDING_MODEL, CHROMA_PERSIST_DIR, RAG_TOP_K

try:
    import chromadb
except ImportError:
    print("[!] ChromaDB not installed. Run: pip install chromadb")
    raise

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    print("[!] sentence-transformers not installed. Run: pip install sentence-transformers")
    raise


class VectorStore:
    """
    Manages two ChromaDB collections for RAG retrieval:
    - legitimate_context: Corporate email styles (Enron)
    - threat_logic: Phishing attack patterns (Phishing-Pot)
    """

    def __init__(self, persist_dir=None):
        """Initialize ChromaDB client and embedding model."""
        self.persist_dir = persist_dir or CHROMA_PERSIST_DIR

        # Initialize ChromaDB with persistent storage (new API for v1.x)
        self.client = chromadb.PersistentClient(path=self.persist_dir)

        # Load embedding model
        print(f"[i] Loading embedding model: {EMBEDDING_MODEL}")
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        print(f"[OK] Embedding model loaded (dim={self.embedder.get_embedding_dimension()})")

        # Collection references (lazy init)
        self._legitimate_collection = None
        self._threat_collection = None

    @property
    def legitimate_collection(self):
        """Get or create the legitimate context collection."""
        if self._legitimate_collection is None:
            self._legitimate_collection = self.client.get_or_create_collection(
                name="legitimate_context",
                metadata={"description": "Enron-style corporate email context for tone/style"}
            )
        return self._legitimate_collection

    @property
    def threat_collection(self):
        """Get or create the threat logic collection."""
        if self._threat_collection is None:
            self._threat_collection = self.client.get_or_create_collection(
                name="threat_logic",
                metadata={"description": "Phishing attack patterns and social engineering logic"}
            )
        return self._threat_collection

    def _embed(self, texts):
        """Generate embeddings for a list of texts."""
        return self.embedder.encode(texts).tolist()

    def build_from_data(self, enron_path, phish_path, batch_size=500):
        """
        Build vector collections from processed JSON data files.

        Args:
            enron_path: Path to enron_clean.json or enron_synthetic.json
            phish_path: Path to phish_clean.json or phish_synthetic.json
            batch_size: Number of documents to embed at once (memory management)
        """
        # Clear old data to avoid duplicates on rebuild
        try:
            self.client.delete_collection("legitimate_context")
            self.client.delete_collection("threat_logic")
        except Exception:
            pass
        self._legitimate_collection = None
        self._threat_collection = None

        # --- Legitimate Context ---
        print(f"\n[i] Loading legitimate emails from: {enron_path}")
        with open(enron_path, "r", encoding="utf-8") as f:
            enron_data = json.load(f)

        enron_docs = []
        enron_ids = []
        enron_metadatas = []

        for email_item in enron_data:
            # Combine subject + body for richer embedding
            subject = email_item.get('subject', '')
            body = email_item.get('body', '')
            doc_text = f"Subject: {subject}\n\n{body}"

            # Truncate very long emails to avoid embedding issues
            if len(doc_text) > 4000:
                doc_text = doc_text[:4000]

            enron_docs.append(doc_text)
            enron_ids.append(email_item["id"])
            enron_metadatas.append({
                "department": str(email_item.get("department", "Unknown")),
                "from": str(email_item.get("from", "Unknown")),
                "type": "legitimate"
            })

        # Embed and add in batches (5000 emails is a lot for one batch)
        print(f"[i] Embedding {len(enron_docs)} legitimate emails (batch_size={batch_size})...")
        for i in range(0, len(enron_docs), batch_size):
            batch_end = min(i + batch_size, len(enron_docs))
            batch_docs = enron_docs[i:batch_end]
            batch_ids = enron_ids[i:batch_end]
            batch_metas = enron_metadatas[i:batch_end]
            batch_embeddings = self._embed(batch_docs)

            self.legitimate_collection.add(
                documents=batch_docs,
                embeddings=batch_embeddings,
                ids=batch_ids,
                metadatas=batch_metas
            )
            print(f"    Batch {i//batch_size + 1}: embedded {batch_end}/{len(enron_docs)}")

        print(f"[OK] Added {len(enron_docs)} docs to 'legitimate_context' collection")

        # --- Threat Logic ---
        print(f"\n[i] Loading phishing patterns from: {phish_path}")
        with open(phish_path, "r", encoding="utf-8") as f:
            phish_data = json.load(f)

        phish_docs = []
        phish_ids = []
        phish_metadatas = []

        for email_item in phish_data:
            # Include metadata in the document text for richer context
            meta = email_item.get("metadata", {})
            subject = email_item.get('subject', '')
            body = email_item.get('body', '')
            doc_text = (
                f"Subject: {subject}\n"
                f"Cialdini Principle: {meta.get('cialdini_principle', 'Unknown')}\n"
                f"Attack Vector: {meta.get('attack_vector', 'Unknown')}\n"
                f"NIST Level: {meta.get('nist_level', 'Unknown')}\n\n"
                f"{body}"
            )

            # Truncate very long emails
            if len(doc_text) > 4000:
                doc_text = doc_text[:4000]

            phish_docs.append(doc_text)
            phish_ids.append(email_item["id"])
            phish_metadatas.append({
                "cialdini_principle": str(meta.get("cialdini_principle", "Unknown")),
                "attack_vector": str(meta.get("attack_vector", "Unknown")),
                "nist_level": str(meta.get("nist_level", 0)),
                "cue_count": str(meta.get("cue_count", 0)),
                "type": "phishing"
            })

        print(f"[i] Embedding {len(phish_docs)} phishing patterns (batch_size={batch_size})...")
        for i in range(0, len(phish_docs), batch_size):
            batch_end = min(i + batch_size, len(phish_docs))
            batch_docs = phish_docs[i:batch_end]
            batch_ids = phish_ids[i:batch_end]
            batch_metas = phish_metadatas[i:batch_end]
            batch_embeddings = self._embed(batch_docs)

            self.threat_collection.add(
                documents=batch_docs,
                embeddings=batch_embeddings,
                ids=batch_ids,
                metadatas=batch_metas
            )
            print(f"    Batch {i//batch_size + 1}: embedded {batch_end}/{len(phish_docs)}")

        print(f"[OK] Added {len(phish_docs)} docs to 'threat_logic' collection")
        print(f"\n[OK] Vector store persisted to: {self.persist_dir}")

    def retrieve(self, collection_name, query, k=None):
        """
        Retrieve the top-k most relevant documents from a collection.

        Args:
            collection_name: "legitimate_context" or "threat_logic"
            query: Search query string
            k: Number of results (defaults to config RAG_TOP_K)

        Returns:
            List of document strings
        """
        k = k or RAG_TOP_K

        if collection_name == "legitimate_context":
            collection = self.legitimate_collection
        elif collection_name == "threat_logic":
            collection = self.threat_collection
        else:
            raise ValueError(f"Unknown collection: {collection_name}")

        # Embed query and search
        query_embedding = self._embed([query])
        results = collection.query(
            query_embeddings=query_embedding,
            n_results=k
        )

        documents = results.get("documents", [[]])[0]
        return documents

    def retrieve_by_principle(self, principle, k=None):
        """
        Retrieve phishing patterns matching a specific Cialdini principle.

        Args:
            principle: One of the 6 Cialdini principles
            k: Number of results

        Returns:
            List of document strings
        """
        k = k or RAG_TOP_K
        results = self.threat_collection.query(
            query_embeddings=self._embed([f"phishing email using {principle} influence tactic"]),
            n_results=k,
            where={"cialdini_principle": principle}
        )
        return results.get("documents", [[]])[0]

    def retrieve_by_nist_level(self, nist_level, k=None):
        """
        Retrieve phishing patterns matching a specific NIST difficulty level.

        Args:
            nist_level: Integer 1-5
            k: Number of results

        Returns:
            List of document strings
        """
        k = k or RAG_TOP_K
        results = self.threat_collection.query(
            query_embeddings=self._embed([f"NIST phish scale difficulty level {nist_level}"]),
            n_results=k,
            where={"nist_level": str(nist_level)}
        )
        return results.get("documents", [[]])[0]

    def get_collection_stats(self):
        """Print statistics about both collections."""
        legit_count = self.legitimate_collection.count()
        threat_count = self.threat_collection.count()
        print(f"\n[i] Vector Store Statistics:")
        print(f"    legitimate_context: {legit_count} documents")
        print(f"    threat_logic:       {threat_count} documents")
        return {"legitimate_context": legit_count, "threat_logic": threat_count}


if __name__ == "__main__":
    # Quick test: build and query
    from src.config import ENRON_DATA_PATH, PHISH_DATA_PATH

    vs = VectorStore()
    vs.build_from_data(ENRON_DATA_PATH, PHISH_DATA_PATH)
    vs.get_collection_stats()

    # Test retrieval
    print("\n--- Test Retrieval: Authority phishing ---")
    results = vs.retrieve("threat_logic", "CEO wire transfer urgent authority", k=2)
    for i, doc in enumerate(results):
        print(f"\n[Result {i+1}]:\n{doc[:200]}...")

    print("\n--- Test Retrieval: Corporate tone ---")
    results = vs.retrieve("legitimate_context", "IT network maintenance scheduled", k=2)
    for i, doc in enumerate(results):
        print(f"\n[Result {i+1}]:\n{doc[:200]}...")

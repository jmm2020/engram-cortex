"""
BM25 Keyword-Based Retrieval

TF-IDF based keyword retrieval (approximate BM25) using scikit-learn.
Part of the engram-cortex hybrid recall stack.
"""

import logging
from dataclasses import dataclass

try:
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

logger = logging.getLogger(__name__)


@dataclass
class BM25Result:
    """Result from BM25 search"""

    document_id: str
    score: float
    document_text: str | None = None


class BM25Retriever:
    """
    TF-IDF based keyword retrieval (approximate BM25).

    Uses scikit-learn's TfidfVectorizer to compute term frequency-inverse
    document frequency scores, then ranks documents by cosine similarity.

    This provides keyword-based retrieval to complement vector similarity,
    catching exact matches and technical terms that embeddings might miss.
    """

    def __init__(
        self,
        max_features: int = 10000,
        ngram_range: tuple[int, int] = (1, 2),
        stop_words: str = "english",
        min_df: int = 1,
        max_df: float = 0.95,
    ):
        """
        Initialize BM25 retriever.

        Args:
            max_features: Maximum number of features (terms) to extract
            ngram_range: Range of n-grams to consider (1,2) = unigrams + bigrams
            stop_words: Stop words to filter ('english' or None)
            min_df: Minimum document frequency for term inclusion
            max_df: Maximum document frequency (0-1.0) to filter common terms
        """
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn is required for BM25 retrieval. Install with: pip install scikit-learn")

        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            stop_words=stop_words,
            min_df=min_df,
            max_df=max_df,
            lowercase=True,
            strip_accents="unicode",
        )

        self.tfidf_matrix = None
        self.document_ids: list[str] = []
        self.document_texts: list[str] = []
        self._is_fitted = False

    def index_documents(self, documents: list[dict[str, str]]) -> int:
        """
        Build TF-IDF index from documents.

        Args:
            documents: List of dicts with 'id' and text fields
                      Expected fields: id, content, title, summary

        Returns:
            Number of documents indexed
        """
        if not documents:
            logger.warning("No documents provided for indexing")
            return 0

        # Extract texts and IDs
        self.document_ids = []
        texts = []

        for doc in documents:
            doc_id = doc.get("id") or doc.get("document_id") or doc.get("memory_id")
            if not doc_id:
                logger.warning(f"Document missing ID, skipping: {doc}")
                continue

            # Prepare text from multiple fields
            text = self._prepare_text(doc)
            if not text.strip():
                logger.warning(f"Document {doc_id} has no text content, skipping")
                continue

            self.document_ids.append(doc_id)
            texts.append(text)
            self.document_texts.append(text)

        if not texts:
            logger.error("No valid documents to index")
            return 0

        # Build TF-IDF matrix
        try:
            self.tfidf_matrix = self.vectorizer.fit_transform(texts)
            self._is_fitted = True
            logger.info(f"Indexed {len(texts)} documents with {self.tfidf_matrix.shape[1]} features")
            return len(texts)
        except Exception as e:
            logger.error(f"Failed to build TF-IDF index: {e}")
            raise

    def search(self, query: str, top_k: int = 10, min_score: float = 0.0) -> list[BM25Result]:
        """
        Search using TF-IDF cosine similarity.

        Args:
            query: Search query string
            top_k: Number of top results to return
            min_score: Minimum score threshold (0-1)

        Returns:
            List of BM25Result objects ranked by score
        """
        if not self._is_fitted:
            raise RuntimeError("BM25 index not built. Call index_documents() first.")

        if not query.strip():
            logger.warning("Empty query provided")
            return []

        try:
            # Transform query to TF-IDF vector
            query_vec = self.vectorizer.transform([query])

            # Compute cosine similarity scores
            scores = cosine_similarity(query_vec, self.tfidf_matrix)[0]

            # Get indices of non-zero scores sorted by score
            non_zero_indices = np.where(scores > min_score)[0]
            ranked_indices = non_zero_indices[np.argsort(-scores[non_zero_indices])]

            # Build results
            results = []
            for idx in ranked_indices[:top_k]:
                results.append(
                    BM25Result(
                        document_id=self.document_ids[idx],
                        score=float(scores[idx]),
                        document_text=self.document_texts[idx] if self.document_texts else None,
                    )
                )

            logger.debug(
                f"BM25 search for '{query[:50]}...' returned "
                f"{len(results)} results (top score: "
                f"{results[0].score if results else 0:.3f})"
            )

            return results

        except Exception as e:
            logger.error(f"BM25 search failed: {e}")
            raise

    def _prepare_text(self, doc: dict[str, str]) -> str:
        """
        Prepare document text for indexing by combining relevant fields.

        Args:
            doc: Document dictionary

        Returns:
            Combined text string
        """
        # Extract text from multiple fields
        parts = []

        # Title/name gets higher weight (repeat 3x)
        title = doc.get("title") or doc.get("name") or ""
        if title:
            parts.extend([title] * 3)

        # Summary/description (repeat 2x)
        summary = doc.get("summary") or doc.get("description") or ""
        if summary:
            parts.extend([summary] * 2)

        # Main content
        content = doc.get("content") or doc.get("text") or ""
        if content:
            # Truncate very long content to avoid memory issues
            if len(content) > 50000:
                content = content[:50000] + "..."
            parts.append(content)

        # Tags/keywords
        tags = doc.get("tags") or doc.get("context_tags") or []
        if tags:
            if isinstance(tags, list):
                parts.append(" ".join(str(t) for t in tags))
            else:
                parts.append(str(tags))

        # File path (for code/knowledge documents)
        file_path = doc.get("file_path") or ""
        if file_path:
            # Extract meaningful parts from file path
            path_parts = file_path.replace("/", " ").replace("_", " ").replace(".", " ")
            parts.append(path_parts)

        return " ".join(filter(None, parts))

    def get_vocabulary_size(self) -> int:
        """Get number of unique terms in vocabulary"""
        if not self._is_fitted:
            return 0
        return len(self.vectorizer.vocabulary_)

    def get_document_count(self) -> int:
        """Get number of indexed documents"""
        return len(self.document_ids)

    def get_term_frequency(self, term: str) -> int:
        """
        Get document frequency for a term.

        Args:
            term: Term to lookup

        Returns:
            Number of documents containing the term
        """
        if not self._is_fitted:
            return 0

        try:
            term_idx = self.vectorizer.vocabulary_.get(term.lower())
            if term_idx is None:
                return 0

            # Count non-zero entries in column
            return int((self.tfidf_matrix[:, term_idx] > 0).sum())
        except Exception:
            return 0

    def rebuild_index(self, documents: list[dict[str, str]]) -> int:
        """
        Rebuild index from scratch (clears existing index).

        Args:
            documents: New documents to index

        Returns:
            Number of documents indexed
        """
        self.tfidf_matrix = None
        self.document_ids = []
        self.document_texts = []
        self._is_fitted = False

        return self.index_documents(documents)

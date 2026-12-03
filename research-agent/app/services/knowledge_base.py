import hashlib
import re

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.services.text_analysis import analyze_text


class KnowledgeBase:
    def __init__(self, persist_directory: str) -> None:
        self.vector_store = Chroma(
            collection_name="research_documents",
            persist_directory=persist_directory,
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150,
        )

    def add_document(self, text: str, source: str) -> int:
        chunks = self.splitter.split_text(text)
        if not chunks:
            return 0
        text_analysis = analyze_text(text[:20_000])
        previous_ids = set(
            self.vector_store.get(where={"source": source}).get("ids", [])
        )
        document_ids = self._document_ids(source, len(chunks))
        documents = [
            Document(
                page_content=chunk,
                metadata={
                    "source": source,
                    "chunk": index,
                    "language": str(text_analysis["language"]),
                    "keywords": ", ".join(text_analysis["keywords"]),
                },
            )
            for index, chunk in enumerate(chunks)
        ]
        self.vector_store.add_documents(documents, ids=document_ids)
        stale_ids = previous_ids.difference(document_ids)
        if stale_ids:
            self.vector_store.delete(ids=list(stale_ids))
        return len(documents)

    def list_sources(self) -> list[dict[str, str | int]]:
        records = self.vector_store.get(include=["metadatas"])
        counts: dict[str, int] = {}
        for metadata in records.get("metadatas") or []:
            if metadata and isinstance(metadata.get("source"), str):
                source = metadata["source"]
                counts[source] = counts.get(source, 0) + 1
        return [
            {"source": source, "chunks": chunks}
            for source, chunks in sorted(counts.items())
        ]

    def analyze_topics(self, topic_count: int = 5) -> dict[str, object]:
        records = self.vector_store.get(
            include=["documents", "metadatas"],
            limit=1000,
        )
        documents = [
            Document(page_content=text, metadata=metadata or {})
            for text, metadata in zip(
                records.get("documents") or [],
                records.get("metadatas") or [],
            )
            if text and text.strip()
        ]
        if len(documents) < 2:
            return {
                "available": False,
                "document_chunks": len(documents),
                "topics": [],
                "reason": "Index at least two document chunks to discover topics.",
            }

        vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=5000,
            ngram_range=(1, 2),
        )
        try:
            matrix = vectorizer.fit_transform(
                [document.page_content for document in documents]
            )
        except ValueError:
            return {
                "available": False,
                "document_chunks": len(documents),
                "topics": [],
                "reason": "The indexed text has too few distinct terms for topic modeling.",
            }
        component_count = min(topic_count, matrix.shape[0], matrix.shape[1])
        if component_count < 2:
            return {
                "available": False,
                "document_chunks": len(documents),
                "topics": [],
                "reason": "At least two distinct terms and chunks are required.",
            }

        model = NMF(
            n_components=component_count,
            init="nndsvda",
            random_state=0,
            max_iter=300,
        )
        assignments = model.fit_transform(matrix).argmax(axis=1)
        terms = vectorizer.get_feature_names_out()
        topics = []
        for topic_index, weights in enumerate(model.components_):
            keyword_indexes = weights.argsort()[-6:][::-1]
            topics.append(
                {
                    "label": " · ".join(terms[index] for index in keyword_indexes[:3]),
                    "keywords": [str(terms[index]) for index in keyword_indexes],
                    "chunks": int((assignments == topic_index).sum()),
                }
            )
        return {
            "available": True,
            "document_chunks": len(documents),
            "topics": topics,
            "reason": None,
        }

    def delete_source(self, source: str) -> bool:
        ids = self.vector_store.get(where={"source": source}).get("ids", [])
        if not ids:
            return False
        self.vector_store.delete(ids=ids)
        return True

    def as_tool(self):
        @tool
        def search_knowledge_base(query: str) -> str:
            """Use hybrid semantic and keyword search over indexed documents."""
            documents = self._hybrid_search(query)
            if not documents:
                return "No matching documents were found in the local knowledge base."
            return "\n\n".join(
                f"Source: {document.metadata.get('source', 'unknown')}\n"
                f"Excerpt: {document.page_content}"
                for document in documents
            )

        return search_knowledge_base

    def _hybrid_search(self, query: str, limit: int = 4) -> list[Document]:
        records = self.vector_store.get(
            include=["documents", "metadatas"],
            limit=5000,
        )
        corpus = records.get("documents") or []
        metadata = records.get("metadatas") or []
        if not corpus:
            return []
        semantic_documents = self.vector_store.similarity_search(query, k=12)
        candidates: dict[str, Document] = {}
        reciprocal_ranks: dict[str, float] = {}

        def identity(document: Document) -> str:
            source = str(document.metadata.get("source", ""))
            chunk = str(document.metadata.get("chunk", ""))
            return f"{source}\0{chunk}\0{hashlib.sha256(document.page_content.encode()).hexdigest()}"

        def add_ranking(documents: list[Document]) -> None:
            for rank, document in enumerate(documents, start=1):
                key = identity(document)
                candidates[key] = document
                reciprocal_ranks[key] = reciprocal_ranks.get(key, 0.0) + 1 / (
                    60 + rank
                )

        add_ranking(semantic_documents)

        if corpus:
            lexical_documents = [
                Document(page_content=text, metadata=metadata[index] or {})
                for index, text in enumerate(corpus)
                if text and text.strip()
            ]
            if any(re.search(r"\w", document.page_content) for document in lexical_documents):
                matrix = TfidfVectorizer(
                    max_features=20_000,
                    ngram_range=(1, 2),
                    token_pattern=r"(?u)\b\w+\b",
                ).fit_transform(
                    [document.page_content for document in lexical_documents] + [query]
                )
                similarities = cosine_similarity(matrix[-1], matrix[:-1])[0]
                lexical_indexes = sorted(
                    range(len(lexical_documents)),
                    key=lambda index: similarities[index],
                    reverse=True,
                )[:12]
                add_ranking([lexical_documents[index] for index in lexical_indexes])

        remaining = sorted(
            candidates,
            key=lambda key: reciprocal_ranks[key],
            reverse=True,
        )
        selected: list[Document] = []
        while remaining and len(selected) < limit:
            best_key = max(
                remaining,
                key=lambda key: reciprocal_ranks[key]
                - 0.01
                * max(
                    (
                        self._token_overlap(
                            candidates[key].page_content,
                            document.page_content,
                        )
                        for document in selected
                    ),
                    default=0.0,
                ),
            )
            selected.append(candidates[best_key])
            remaining.remove(best_key)
        return selected

    @staticmethod
    def _token_overlap(first: str, second: str) -> float:
        first_tokens = set(first.casefold().split())
        second_tokens = set(second.casefold().split())
        union = first_tokens | second_tokens
        return len(first_tokens & second_tokens) / len(union) if union else 0.0

    @staticmethod
    def _document_ids(source: str, chunk_count: int) -> list[str]:
        return [
            hashlib.sha256(f"{source}\0{index}".encode("utf-8")).hexdigest()
            for index in range(chunk_count)
        ]

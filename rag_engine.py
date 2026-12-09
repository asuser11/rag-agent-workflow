import os
import numpy as np
from pypdf import PdfReader
from google import genai


class SimpleRAG:
    """Lightweight RAG engine supporting .txt and .pdf documents with cosine similarity search."""

    def __init__(self, client: genai.Client, embed_model: str = "gemini-embedding-001"):
        self.client = client
        self.embed_model = embed_model
        self.chunks: list[dict] = []
        self.embeddings: np.ndarray | None = None

    def load_documents(self, folder_path: str, chunk_size: int = 350, overlap: int = 50) -> int:
        raw_docs = []
        for filename in sorted(os.listdir(folder_path)):
            file_path = os.path.join(folder_path, filename)
            if filename.endswith(".txt"):
                with open(file_path, "r", encoding="utf-8") as f:
                    raw_docs.append((filename, f.read()))
            elif filename.endswith(".pdf"):
                reader = PdfReader(file_path)
                text = "\n".join(page.extract_text() or "" for page in reader.pages)
                raw_docs.append((filename, text))

        self.chunks = []
        for source, text in raw_docs:
            start = 0
            while start < len(text):
                chunk_text = text[start : start + chunk_size].strip()
                if chunk_text:
                    self.chunks.append({"source": source, "text": chunk_text})
                start += chunk_size - overlap

        if not self.chunks:
            return 0

        texts = [c["text"] for c in self.chunks]
        resp = self.client.models.embed_content(model=self.embed_model, contents=texts)
        vectors = np.array([e.values for e in resp.embeddings], dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self.embeddings = vectors / np.clip(norms, 1e-10, None)
        return len(self.chunks)

    def retrieve(self, query: str, top_k: int = 3, min_score: float = 0.45) -> list[dict]:
        if self.embeddings is None or not self.chunks:
            return []

        q_resp = self.client.models.embed_content(model=self.embed_model, contents=query)
        q_vec = np.array(q_resp.embeddings[0].values, dtype=np.float32)
        q_vec = q_vec / max(np.linalg.norm(q_vec), 1e-10)

        scores = self.embeddings @ q_vec
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            score = float(scores[idx])
            if score >= min_score:
                results.append({
                    "source": self.chunks[idx]["source"],
                    "score": round(score, 3),
                    "text": self.chunks[idx]["text"],
                })
        return results

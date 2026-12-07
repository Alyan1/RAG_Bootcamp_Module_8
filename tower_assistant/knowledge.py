"""Technical knowledge: section chunking of the three reference files and advanced retrieval.

Advanced retrieval = query transformation (exact model + code, site-register lookup, live-data expansion)
-> metadata filter (drop sections whose title names a different model)
-> hybrid search (BM25 + FAISS, Reciprocal Rank Fusion)
-> FlashRank cross-encoder reranking, fused with the hybrid order; exact model + code sections first.
"""
import re
import tempfile
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from .config import CODE_RE, DATA_DIR, MODEL_RE, tokenize

KB_FILES = ["equipment_manual.txt", "troubleshooting_guide.txt", "safety_escalation_sop.txt"]
SECTION_RE = re.compile(r"^((?:EM|TG|SOP)-\d{2}) \| (.+)$", re.M)
LIVE_RE = re.compile(r"\b(current|currently|right now|live|real[- ]time|at the moment)\b", re.I)


def load_chunks():
    """One chunk per section (EM-01 ... SOP-09); a section longer than 900 characters would be split further."""
    from langchain_core.documents import Document
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=100)
    chunks = []
    for fname in KB_FILES:
        text = (DATA_DIR / "knowledge_base" / fname).read_text(encoding="utf-8")
        doc_title = text.split("\n\n")[0].splitlines()[1]
        revision = re.search(r"Revision ([\d.]+)", text).group(1)
        sections = list(SECTION_RE.finditer(text))
        for i, m in enumerate(sections):
            body = text[m.end(): sections[i + 1].start() if i + 1 < len(sections) else len(text)].strip()
            section_id, title = m.group(1), m.group(2)
            title_model = MODEL_RE.search(title)
            for j, piece in enumerate([body] if len(body) <= 900 else splitter.split_text(body), 1):
                chunks.append(Document(page_content=f"{section_id} | {title}\n{piece}", metadata={
                    "chunk_id": f"{section_id}#c{j}", "section_id": section_id, "title": title,
                    "source_file": f"knowledge_base/{fname}", "doc_title": doc_title, "revision": revision,
                    "title_model": title_model.group(1) if title_model else None, "title_codes": CODE_RE.findall(title)}))
    return chunks


def rrf(lists, k=60):
    scores = defaultdict(float)
    for lst in lists:
        for rank, cid in enumerate(lst, 1):
            scores[cid] += 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


class Knowledge:
    def __init__(self, embedding_model, sites):
        from flashrank import Ranker
        from langchain_community.vectorstores import FAISS
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        from rank_bm25 import BM25Okapi

        self.sites = sites
        self.chunks = load_chunks()
        self.docs = {c.metadata["chunk_id"]: c for c in self.chunks}
        self.chunk_ids = list(self.docs)
        self.embeddings = GoogleGenerativeAIEmbeddings(model=embedding_model)
        self.vectorstore = FAISS.from_documents(self.chunks, self.embeddings, ids=self.chunk_ids)
        self.bm25 = BM25Okapi([tokenize(self.docs[c].page_content) for c in self.chunk_ids])
        self.ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir=str(Path(tempfile.gettempdir()) / "flashrank"))
        self._embed_query = lru_cache(maxsize=512)(self.embeddings.embed_query)   # repeat questions cost no API call

    def basic_retrieve(self, question, k=4):
        return self.vectorstore.similarity_search_by_vector(self._embed_query(question), k=k)

    def transform_query(self, question, site_id=None, model=None, code=None):
        q_models, q_codes = MODEL_RE.findall(question), CODE_RE.findall(question)
        model = model or (q_models[0] if q_models else self.sites[site_id]["equipment_model"] if site_id in self.sites else None)
        code = code or (q_codes[0] if q_codes else None)
        live = "no live telemetry real-time data unavailable" if LIVE_RE.search(question) else None
        return {"query": " ".join(x for x in [model, code, question, live] if x), "model": model, "code": code}

    def advanced_retrieve(self, question, site_id=None, model=None, code=None, k=4, candidates=12):
        from flashrank import RerankRequest
        tq = self.transform_query(question, site_id, model, code)
        ok = lambda meta: tq["model"] is None or meta["title_model"] in (None, tq["model"])          # metadata filter
        semantic = [d.metadata["chunk_id"] for d in self.vectorstore.similarity_search_by_vector(
            self._embed_query(tq["query"]), k=candidates, filter=ok, fetch_k=len(self.docs))]
        scores = self.bm25.get_scores(tokenize(tq["query"]))
        keyword = [self.chunk_ids[i] for i in sorted(range(len(self.chunk_ids)), key=lambda i: -scores[i])
                   if scores[i] > 0 and ok(self.docs[self.chunk_ids[i]].metadata)][:candidates]
        hybrid = rrf([semantic, keyword])[:candidates]                                                 # hybrid search
        reranked = [r["id"] for r in self.ranker.rerank(RerankRequest(
            query=tq["query"], passages=[{"id": c, "text": self.docs[c].page_content} for c in hybrid]))]   # reranking
        order = rrf([hybrid, reranked])
        if tq["code"]:                                                                                 # exact model+code first
            order.sort(key=lambda c: not (tq["code"] in self.docs[c].metadata["title_codes"]
                                          and self.docs[c].metadata["title_model"] in (None, tq["model"])))
        return [self.docs[c] for c in order[:k]], tq

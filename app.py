from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_qdrant import QdrantVectorStore, FastEmbedSparse, RetrievalMode
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank
import time
from qdrant_client import models
import hashlib
import redis
import json

load_dotenv()

COLLECTION_NAME = "wiki_10m_arch"
QDRANT_URL = "http://localhost:6333"
REDIS_URL = "redis://localhost:6379/0"
EMBED_DIM = 1024
CACHE_TTL_SECONDS = 3600

app = FastAPI(title="RAG APP")
r = redis.from_url(REDIS_URL, decode_responses=True)

dense_embeddings = OpenAIEmbeddings(model="text-embedding-3-small", dimensions=EMBED_DIM)
sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")
vector_store = QdrantVectorStore.from_existing_collection(
    embedding=dense_embeddings,
    sparse_embedding=sparse_embeddings,
    collection_name=COLLECTION_NAME,
    url=QDRANT_URL,
    retrieval_mode=RetrievalMode.HYBRID,
    vector_name="dense",
    sparse_vector_name="bm25"
)

reranker = FlashrankRerank(model="ms-marco-MiniLM-L-12-v2", top_n=6)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a precise research assistant. Answer the user's question using ONLY "
        "the provided context. Cite your sources inline using [doc_id]. "
        "If the answer is not in the context, say 'I do not have enough information in the provided documents.'\n\n"
        "Context:\n{context}"
    ),
    (
        "human", 
        "{question}"
    )
])
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)

def format_docs(docs):
    return "\n\n---\n\n".join(
        f"[{doc.metadata['doc_id']} | {doc.metadata['title']}]\n{doc.page_content}"
        for doc in docs
    )

def build_cache_key(tenant_id: str, user_groups: list[str], question: str) -> str:
    tenant_ver = r.get(f"rag:tenant_ver:{tenant_id}") or "1"
    norm_groups = ",".join(sorted(set(g.strip().lower() for g in user_groups)))
    norm_question = " ".join(question.strip().lower().split())
    digest = hashlib.sha256(f"{norm_groups}|{norm_question}".encode()).hexdigest()[:24]
    return f"rag:cache:{tenant_id}:v{tenant_ver}:{digest}"

class AskRequest(BaseModel):
    question: str
    tenant_id: str = "acme_corp"
    user_groups: list[str] = ["public"]

@app.post("/ask")
def ask(req: AskRequest):
    start_time = time.perf_counter()

    cache_key = build_cache_key(req.tenant_id, req.user_groups, req.question)
    cached_payload = r.get(cache_key)
    if cached_payload:
        data = json.loads(cached_payload)
        total_ms = round((time.perf_counter() - start_time) * 1000, 2)
        data["cache_hit"] = True
        data["latency_ms"] = {"retrieval_and_rerank": 0.0, "total": total_ms}
        return data

    rbac_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="metadata.tenant_id",
                match=models.MatchValue(value=req.tenant_id)
            ),
            models.FieldCondition(
                key="metadata.acl_groups",
                match=models.MatchAny(any=req.user_groups)
            )
        ]
    )

    search_params = models.SearchParams(
        quantization=models.QuantizationSearchParams(
            rescore=True,
            oversampling=2.0,
        )
    )

    base_retriever = vector_store.as_retriever(
        search_kwargs={
            "k": 40, 
            "filter": rbac_filter, 
            "search_params": search_params
        }
    )
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=reranker,
        base_retriever=base_retriever
    )
    reranked_docs = compression_retriever.invoke(req.question)
    retrieval_ms = round((time.perf_counter() - start_time) * 1000, 2)

    if not reranked_docs:
        response = {
            "answer": "I do not have enough authorized information to answer this.",
            "cache_hit": False,
            "latency_ms": {"retrieval_and_rerank": retrieval_ms, "total": retrieval_ms},
            "sources": [],
        }
        r.setex(cache_key, CACHE_TTL_SECONDS, json.dumps(response))
        return response

    rag_chain = (
        {"context": lambda _: format_docs(reranked_docs), "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    answer = rag_chain.invoke(req.question)
    total_ms = round((time.perf_counter() - start_time) * 1000, 2)

    unique_sources = {}
    for doc in reranked_docs:
        doc_id = doc.metadata["doc_id"]
        score = round(float(doc.metadata.get("relevance_score", 0.0)), 4)
        if doc_id not in unique_sources:
            unique_sources[doc_id] = {
                "doc_id": doc_id,
                "title": doc.metadata["title"],
                "top_rerank_score": score,
                "matched_chunks": 1,
            }
        else:
            unique_sources[doc_id]["matched_chunks"] += 1
            unique_sources[doc_id]["top_rerank_score"] = max(
                unique_sources[doc_id]["top_rerank_score"], score
            )

    response = {
        "answer": answer,
        "cache_hit": False,
        "latency_ms": {"retrieval_and_rerank": retrieval_ms, "total": total_ms},
        "sources": list(unique_sources.values()),
    }
    r.setex(cache_key, CACHE_TTL_SECONDS, json.dumps(response))
    return response


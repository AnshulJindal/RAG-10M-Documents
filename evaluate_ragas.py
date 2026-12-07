import requests
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore, FastEmbedSparse, RetrievalMode
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank
from ragas import evaluate, EvaluationDataset, SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import Faithfulness, AnswerRelevancy, LLMContextPrecisionWithoutReference

load_dotenv()

API_URL = "http://127.0.0.1:8000/ask"
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "wiki_10m_arch"
EMBED_DIM = 1024

TEST_CASES = [
    {
        "question": "What is Anarchism and what institutions does it seek to abolish?",
        "tenant_id": "acme_corp",
        "user_groups": ["public"],
    },
    {
        "question": "How is anarchism historically related to the socialist movement?",
        "tenant_id": "acme_corp",
        "user_groups": ["public"],
    },
    {
        "question": "What is the quarterly revenue of Globex Corp in 2026?",  # Out-of-corpus negative test
        "tenant_id": "acme_corp",
        "user_groups": ["public"],
    },
]

def get_retrieved_contexts(question: str, tenant_id: str, user_groups: list[str]) -> list[str]:
    dense_embeddings = OpenAIEmbeddings(model="text-embedding-3-small", dimensions=EMBED_DIM)
    sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")
    vector_store = QdrantVectorStore.from_existing_collection(
        embedding=dense_embeddings,
        sparse_embedding=sparse_embeddings,
        collection_name=COLLECTION_NAME,
        url=QDRANT_URL,
        retrieval_mode=RetrievalMode.HYBRID,
        vector_name="dense",
        sparse_vector_name="bm25",
    )
    rbac_filter = models.Filter(
        must=[
            models.FieldCondition(key="metadata.tenant_id", match=models.MatchValue(value=tenant_id)),
            models.FieldCondition(key="metadata.acl_groups", match=models.MatchAny(any=user_groups)),
        ]
    )
    retriever = ContextualCompressionRetriever(
        base_compressor=FlashrankRerank(model="ms-marco-MiniLM-L-12-v2", top_n=6),
        base_retriever=vector_store.as_retriever(search_kwargs={"k": 40, "filter": rbac_filter}),
    )
    docs = retriever.invoke(question)
    return [d.page_content for d in docs]

def main():
    samples = []
    for case in TEST_CASES:
        resp = requests.post(API_URL, json=case, timeout=30).json()
        contexts = get_retrieved_contexts(case["question"], case["tenant_id"], case["user_groups"])
        samples.append(
            SingleTurnSample(
                user_input=case["question"],
                response=resp["answer"],
                retrieved_contexts=contexts,
            )
        )

    dataset = EvaluationDataset(samples=samples)
    judge_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini", temperature=0.0))
    judge_emb = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model="text-embedding-3-small"))

    metrics = [
        Faithfulness(llm=judge_llm),
        AnswerRelevancy(llm=judge_llm, embeddings=judge_emb),
        LLMContextPrecisionWithoutReference(llm=judge_llm),
    ]

    result = evaluate(dataset=dataset, metrics=metrics)
    print("\n=== Ragas Quality Report ===")
    print(result)
    df = result.to_pandas()
    df.to_csv("ragas_benchmark_report.csv", index=False)
    print("Saved detailed per-question scores to ragas_benchmark_report.csv")

if __name__ == "__main__":
    main()
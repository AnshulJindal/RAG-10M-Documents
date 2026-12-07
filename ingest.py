from dotenv import load_dotenv
from datasets import load_dataset
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient, models
from qdrant_client.http.models import Distance, VectorParams, SparseVectorParams, Modifier
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore, FastEmbedSparse, RetrievalMode
from langchain_classic.indexes import SQLRecordManager, index
import time
import redis

load_dotenv()

COLLECTION_NAME = "wiki_10m_arch"
QDRANT_URL = "http://localhost:6333"
POSTGRES_URL = "postgresql+psycopg2://rag:ragpassword@localhost:5432/rag_meta"
REDIS_URL = "redis://localhost:6379/0"
EMBED_DIM = 1024
DOC_LIMIT = 10000

TENANTS = ["acme_corp", "globex_inc"]
ACL_GROUPS = [["public"], ["engineering"], ["finance"], ["engineering", "security"]]

def main():
    client = QdrantClient(url=QDRANT_URL, prefer_grpc=True)
    r = redis.from_url(REDIS_URL, decode_responses=True)

    if not client.collection_exists(collection_name=COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={
                "dense":VectorParams(
                    size=EMBED_DIM, 
                    distance=Distance.COSINE, 
                    on_disk=True
                )
            },
            quantization_config=models.ScalarQuantization(
                scalar=models.ScalarQuantizationConfig(
                    type=models.ScalarType.INT8, 
                    quantile=0.99, 
                    always_ram=True
                )
            ),
            hnsw_config=models.HnswConfigDiff(on_disk=True),
            sparse_vectors_config={
                "bm25":SparseVectorParams(modifier=Modifier.IDF)
            }
        )
        
        client.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name="metadata.tenant_id",
            field_schema=models.KeywordIndexParams(
                type=models.PayloadSchemaType.KEYWORD,
                is_tenant=True
            )
        )
        client.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name="metadata.acl_groups", 
            field_schema=models.PayloadSchemaType.KEYWORD
        )
        print("Created Qdrant collection (INT8 quantized + disk-tiered + is_tenant).")

    dense_embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        dimensions=EMBED_DIM,
        chunk_size=500
    )
    sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=dense_embeddings,
        sparse_embedding=sparse_embeddings,
        retrieval_mode=RetrievalMode.HYBRID,
        vector_name="dense",
        sparse_vector_name="bm25",
    )

    record_manager = SQLRecordManager(
        namespace=f"qdrant/{COLLECTION_NAME}",
        db_url=POSTGRES_URL,
    )
    record_manager.create_schema()
    
    print(f"Streaming {DOC_LIMIT} wikipedia articles...")
    dataset = load_dataset(
        "wikimedia/wikipedia",
        "20231101.en",
        split="train",
        streaming=True
    )

    raw_docs = []
    for idx, row in enumerate(dataset):
        if len(row["text"]) < 500:
            continue
        tenant = TENANTS[len(raw_docs) % len(TENANTS)]
        groups = ACL_GROUPS[len(raw_docs) % len(ACL_GROUPS)]
        raw_docs.append(
            Document(
                page_content=f"# {row['title']}\n\n{row['text']}",
                metadata={
                    "doc_id": f"wiki_{row['id']}",
                    "title": row["title"],
                    "tenant_id": tenant,
                    "acl_groups": groups
                }
            )
        )
        if len(raw_docs) >= DOC_LIMIT:
            break

    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=120)
    chunks = splitter.split_documents(raw_docs)
    print(f"\nIndexing {len(chunks)} chunks with PostgreSQL deduplication...")

    start = time.perf_counter()
    stats = index(
        chunks,
        record_manager,
        vector_store,
        cleanup="incremental",
        source_id_key="doc_id",
    )
    elapsed = round(time.perf_counter() - start, 2)
    print(f"Done in {elapsed}s! Stats: {stats}")

    if stats["num_added"] > 0 or stats["num_updated"] > 0 or stats["num_deleted"] > 0:
        for tenant in TENANTS:
            new_ver = r.incr(f"rag:tenant_ver:{tenant}")
            print(f"Bumped Redis cache version for {tenant} -> v{new_ver}")

if __name__ == "__main__":
    main()
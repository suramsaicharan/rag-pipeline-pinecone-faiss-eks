"""
RAG Retrieval Server — FastAPI with Pinecone + FAISS + OpenTelemetry tracing
"""
import logging, time, os
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pinecone, faiss, numpy as np
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.jaeger.thrift import JaegerExporter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

tracer_provider = TracerProvider()
tracer_provider.add_span_processor(BatchSpanProcessor(
    JaegerExporter(agent_host_name="jaeger", agent_port=6831)))
trace.set_tracer_provider(tracer_provider)
tracer = trace.get_tracer(__name__)

app = FastAPI(title="RAG Retrieval Server", version="1.0.0")

class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    store: str = "pinecone"
    filters: Optional[dict] = None

class RetrievedDoc(BaseModel):
    doc_id: str
    content: str
    score: float
    metadata: dict

class QueryResponse(BaseModel):
    query: str
    results: List[RetrievedDoc]
    latency_ms: float
    store_used: str

class RAGRetriever:
    def __init__(self):
        pinecone.init(api_key=os.environ["PINECONE_API_KEY"], environment="us-east-1-aws")
        self.pinecone_index = pinecone.Index(os.environ.get("PINECONE_INDEX", "huntington-docs"))
        self.faiss_index = faiss.read_index(os.environ.get("FAISS_INDEX_PATH", "/data/faiss.index"))
        logger.info(f"FAISS index: {self.faiss_index.ntotal} vectors loaded")

    def retrieve_pinecone(self, embedding, top_k, filters=None):
        with tracer.start_as_current_span("pinecone_query"):
            response = self.pinecone_index.query(
                vector=embedding, top_k=top_k, filter=filters, include_metadata=True)
            return [{"doc_id": m.id, "content": m.metadata.get("content",""),
                     "score": m.score, "metadata": m.metadata} for m in response.matches]

    def retrieve_faiss(self, embedding, top_k):
        with tracer.start_as_current_span("faiss_query"):
            q = np.array(embedding).reshape(1,-1).astype("float32")
            scores, indices = self.faiss_index.search(q, top_k)
            return [{"doc_id": str(idx), "content": "", "score": float(s), "metadata": {}}
                    for s, idx in zip(scores[0], indices[0]) if idx != -1]

retriever: Optional[RAGRetriever] = None

@app.on_event("startup")
async def startup():
    global retriever
    retriever = RAGRetriever()

@app.post("/retrieve", response_model=QueryResponse)
async def retrieve(request: QueryRequest):
    if not retriever:
        raise HTTPException(status_code=503, detail="Retriever not ready")
    start = time.time()
    embedding = np.random.randn(768).tolist()  # Replace with real embedding call
    results = (retriever.retrieve_pinecone(embedding, request.top_k, request.filters)
               if request.store == "pinecone"
               else retriever.retrieve_faiss(embedding, request.top_k))
    latency = (time.time() - start) * 1000
    return QueryResponse(query=request.query, results=[RetrievedDoc(**r) for r in results],
                        latency_ms=latency, store_used=request.store)

@app.get("/health")
async def health():
    return {"status": "healthy"}

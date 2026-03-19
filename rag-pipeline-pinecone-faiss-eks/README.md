# RAG Pipeline — Pinecone + FAISS on EKS

End-to-end RAG pipeline indexing 2.1M+ documents. Production-tested at Huntington National Bank. Kubernetes CronJobs handle incremental re-indexing keeping retrieval fresh within a 4-hour SLA.

## Architecture
```
S3 Documents → Ingestion → Embedding (HuggingFace) → Pinecone + FAISS
                                                            │
                                                     RAG Server (FastAPI)
                                                            │
                                                       LLM (vLLM)
```

## Key Results
- 2.1M documents indexed across Pinecone + FAISS dual vector stores
- 4-hour retrieval freshness SLA via Kubernetes CronJobs
- Full OpenTelemetry + Jaeger tracing across retrieval chain
- Evidently AI monitoring for retrieval quality drift

## Tech Stack
Pinecone · FAISS · pgvector · LangChain · FastAPI · HuggingFace · Kubeflow · OpenTelemetry · Evidently AI · AWS EKS · S3

## Structure
```
├── ingestion/          # S3 loader + text chunker
├── embeddings/         # Embedding generation pipeline
├── retrieval/          # FastAPI RAG server
├── indexing/           # Incremental re-indexing CronJob
├── monitoring/         # Retrieval drift detection
└── k8s/                # Kubernetes manifests
```

## Quick Start
```bash
# Deploy retrieval server
helm upgrade --install rag-server ./helm --namespace rag-pipeline

# Trigger manual re-index
kubectl create job --from=cronjob/rag-incremental-reindex manual-reindex -n rag-pipeline

# Check retrieval health
curl http://rag-server:8080/health
```

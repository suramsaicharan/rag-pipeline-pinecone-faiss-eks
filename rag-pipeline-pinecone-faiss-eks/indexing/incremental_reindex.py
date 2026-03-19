"""
Incremental Re-indexing — detects changed S3 docs and re-indexes them
Runs every 4 hours via Kubernetes CronJob to maintain retrieval freshness SLA
"""
import logging, time, json, os
import boto3, pinecone
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BUCKET = os.environ.get("S3_BUCKET", "huntington-docs")
STATE_KEY = "indexing/last_run_state.json"
BATCH_SIZE = 128

def load_state(s3):
    try:
        resp = s3.get_object(Bucket=BUCKET, Key=STATE_KEY)
        return json.loads(resp["Body"].read())
    except Exception:
        return {"last_run_timestamp": 0}

def save_state(s3, state):
    s3.put_object(Bucket=BUCKET, Key=STATE_KEY, Body=json.dumps(state))

def get_changed_docs(s3, since: float):
    paginator = s3.get_paginator("list_objects_v2")
    changed = []
    for page in paginator.paginate(Bucket=BUCKET, Prefix="knowledge-base/"):
        for obj in page.get("Contents", []):
            if obj["LastModified"].timestamp() > since:
                changed.append(obj["Key"])
    logger.info(f"{len(changed)} documents changed since last run")
    return changed

def reindex(keys, model, index, s3):
    for i in range(0, len(keys), BATCH_SIZE):
        batch = keys[i:i+BATCH_SIZE]
        texts, ids, metas = [], [], []
        for key in batch:
            try:
                content = s3.get_object(Bucket=BUCKET, Key=key)["Body"].read().decode()
                texts.append(content[:2000])
                ids.append(key.replace("/","-"))
                metas.append({"source": key, "indexed_at": time.time()})
            except Exception as e:
                logger.error(f"Load failed {key}: {e}")
        if texts:
            embeddings = model.encode(texts, normalize_embeddings=True).tolist()
            index.upsert(vectors=list(zip(ids, embeddings, metas)))
            logger.info(f"Upserted {len(texts)} vectors")

def main():
    s3 = boto3.client("s3")
    model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cuda")
    pinecone.init(api_key=os.environ["PINECONE_API_KEY"], environment="us-east-1-aws")
    index = pinecone.Index(os.environ.get("PINECONE_INDEX","huntington-docs"))
    state = load_state(s3)
    changed = get_changed_docs(s3, state["last_run_timestamp"])
    if changed:
        reindex(changed, model, index, s3)
    state["last_run_timestamp"] = time.time()
    save_state(s3, state)
    logger.info("Incremental re-index complete")

if __name__ == "__main__":
    main()

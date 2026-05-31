"""Module 8 — Core Skills Drill: RAG Basics.

Three operational primitives for RAG: embed a sentence, verify a Weaviate
connection, ingest a small set of objects with externally-supplied vectors.

Submit by branching `drill-8-rag-basics`, opening a PR, pasting the PR URL
into TalentLMS → Module 8 → Core Skills Drill.
"""

import numpy as np
import weaviate
from sentence_transformers import SentenceTransformer
# Load the model once at module level as suggested in the hints for optimal speed
MODEL = SentenceTransformer("all-MiniLM-L6-v2")

def embed_text(text: str) -> np.ndarray:
    """Return a 384-dim float32 numpy vector for the input string.

    Use sentence-transformers' all-MiniLM-L6-v2.

    Hint:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        v = model.encode(text, convert_to_numpy=True).astype(np.float32)
    """
    # load all-MiniLM-L6-v2 (consider loading once at module level for speed)
    # encode the text and return as float32 numpy array of shape (384,)
    vector = MODEL.encode(text, convert_to_numpy=True).astype(np.float32)
    return vector


def weaviate_ready(url: str) -> bool:
    """Return True if Weaviate at `url` is reachable and ready, else False.

    Wrap in try/except so a non-running Weaviate returns False rather than
    raising a connection error.
    """
    # try weaviate.Client(url).is_ready(); return False on any exception
    try:
        client = weaviate.Client(url)
        return client.is_ready()
    except Exception:
        return False


def ingest_corpus(client: weaviate.Client, class_name: str, items: list[dict]) -> int:
    """Ingest items into the named class. Return the count of ingested objects.

    Each item is {"title": str, "text": str, "vector": list[float]}.

    If the class does not exist, create it with:
      - properties: title (text), text (text, BM25-indexed)
      - vectorizer: "none"

    Use client.batch (or with client.batch as batch:) and remember to flush.
    Verify the count via:
      client.query.aggregate(class_name).with_meta_count().do()
    """
    # if class_name not in client.schema, create it (vectorizer "none")
    if not client.schema.exists(class_name):
        class_schema = {
            "class": class_name,
            "vectorizer": "none",  # We supply vectors externally from our process
            "properties": [
                {"name": "title", "dataType": ["text"]},
                {"name": "text", "dataType": ["text"]}  # Automatically BM25-indexed by default
            ]
        }
        client.schema.create_class(class_schema)

    # batch-add each item with vector=item["vector"]
    with client.batch(batch_size=100) as batch:
        for item in items:
            properties = {
                "title": item["title"],
                "text": item["text"]
            }
            batch.add_data_object(
                data_object=properties,
                class_name=class_name,
                vector=item["vector"]
            )

    # flush the batch
    aggregate_result = (
        client.query
        .aggregate(class_name)
        .with_meta_count()
        .do()
    )

    # query the aggregate count and return it
    try:
        count = aggregate_result["data"]["Aggregate"][class_name][0]["meta"]["count"]
        return int(count)
    except (KeyError, IndexError, TypeError):
        return 0

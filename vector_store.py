"""
vector_store.py - Pinecone vector database operations
Handles embedding generation and upsert/query operations
"""

import os
import logging
import time
from typing import List, Dict, Optional
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "ke-callcenter")
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSION = 1536  # text-embedding-3-small dimension


def get_openai_client():
    from openai import OpenAI
    return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def get_pinecone_index():
    """Initialize and return Pinecone index."""
    from pinecone import Pinecone, ServerlessSpec

    pc = Pinecone(api_key=PINECONE_API_KEY)

    # Check if index exists, create if not
    existing_indexes = [idx.name for idx in pc.list_indexes()]

    if PINECONE_INDEX_NAME not in existing_indexes:
        logger.info(f"Creating Pinecone index: {PINECONE_INDEX_NAME}")
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        # Wait for index to be ready
        while not pc.describe_index(PINECONE_INDEX_NAME).status["ready"]:
            logger.info("Waiting for index to be ready...")
            time.sleep(2)
        logger.info("Index ready!")

    return pc.Index(PINECONE_INDEX_NAME)


def generate_embeddings(texts: List[str]) -> List[List[float]]:
    """Generate embeddings using OpenAI text-embedding-3-small."""
    client = get_openai_client()
    embeddings = []

    # Process in batches of 100
    batch_size = 100
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        logger.info(f"Generating embeddings for batch {i//batch_size + 1}...")

        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch,
        )
        batch_embeddings = [item.embedding for item in response.data]
        embeddings.extend(batch_embeddings)
        time.sleep(0.5)  # Rate limiting

    return embeddings


def ingest_chunks(chunks: List[Dict]) -> int:
    """Ingest chunks into Pinecone vector database."""
    if not chunks:
        logger.warning("No chunks to ingest")
        return 0

    logger.info(f"Starting ingestion of {len(chunks)} chunks...")

    index = get_pinecone_index()

    # Generate embeddings for all chunks
    texts = [chunk["text"] for chunk in chunks]
    embeddings = generate_embeddings(texts)

    # Prepare vectors for upsert
    vectors = []
    for chunk, embedding in zip(chunks, embeddings):
        vectors.append({
            "id": chunk["id"],
            "values": embedding,
            "metadata": {
                **chunk["metadata"],
                "text": chunk["text"][:1000],  # Store text in metadata for retrieval
            },
        })

    # Upsert in batches of 100
    batch_size = 100
    total_upserted = 0
    for i in range(0, len(vectors), batch_size):
        batch = vectors[i : i + batch_size]
        index.upsert(vectors=batch)
        total_upserted += len(batch)
        logger.info(f"Upserted {total_upserted}/{len(vectors)} vectors")
        time.sleep(0.5)

    logger.info(f"✅ Successfully ingested {total_upserted} chunks into Pinecone")
    return total_upserted


def query_knowledge_base(query: str, top_k: int = 3) -> List[Dict]:
    """
    Query the Pinecone vector database for relevant KE information.
    Returns top_k most relevant chunks.
    """
    client = get_openai_client()
    index = get_pinecone_index()

    # Generate embedding for query
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=[query],
    )
    query_embedding = response.data[0].embedding

    # Query Pinecone
    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True,
    )

    # Format results
    formatted = []
    for match in results.matches:
        formatted.append({
            "score": round(match.score, 4),
            "text": match.metadata.get("text", ""),
            "url": match.metadata.get("url", ""),
            "title": match.metadata.get("title", ""),
            "type": match.metadata.get("type", ""),
        })

    return formatted


def get_index_stats() -> Dict:
    """Get statistics about the Pinecone index."""
    try:
        index = get_pinecone_index()
        stats = index.describe_index_stats()
        return {
            "total_vectors": stats.total_vector_count,
            "dimension": stats.dimension,
            "index_name": PINECONE_INDEX_NAME,
        }
    except Exception as e:
        logger.error(f"Error getting index stats: {e}")
        return {"error": str(e)}


if __name__ == "__main__":
    # Test query
    results = query_knowledge_base("How do I pay my electricity bill?")
    for r in results:
        print(f"\nScore: {r['score']}")
        print(f"Title: {r['title']}")
        print(f"Text: {r['text'][:200]}...")

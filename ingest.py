"""
ingest.py - One-time script to scrape KE website and populate Pinecone
Run this before starting the main application.
"""

import logging
import sys
from scraper import scrape_ke_website
from vector_store import ingest_chunks, get_index_stats

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def main():
    print("=" * 60)
    print("  K-Electric Call Center - Data Ingestion Pipeline")
    print("=" * 60)
    print()

    # Step 1: Scrape KE website
    print("📡 Step 1: Scraping K-Electric website...")
    chunks = scrape_ke_website()
    print(f"   ✅ Collected {len(chunks)} knowledge chunks\n")

    if not chunks:
        print("❌ No data scraped. Check network connectivity.")
        sys.exit(1)

    # Step 2: Ingest into Pinecone
    print("🗄️  Step 2: Ingesting into Pinecone vector database...")
    total = ingest_chunks(chunks)
    print(f"   ✅ Ingested {total} vectors\n")

    # Step 3: Verify
    print("🔍 Step 3: Verifying ingestion...")
    stats = get_index_stats()
    print(f"   Index: {stats.get('index_name')}")
    print(f"   Total vectors: {stats.get('total_vectors')}")
    print(f"   Dimension: {stats.get('dimension')}")
    print()
    print("✅ Data ingestion complete! You can now start the FastAPI server.")
    print("   Run: uvicorn main:app --reload --port 8000")


if __name__ == "__main__":
    main()

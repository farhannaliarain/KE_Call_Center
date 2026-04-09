"""
scraper.py - Scrapes K-Electric website for knowledge base data
"""

import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import time
import logging
from typing import List, Dict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_URL = "https://www.ke.com.pk"

# Key pages to scrape from KE website
TARGET_PATHS = [
    "/",
    "/residential/",
    "/business/",
    "/about-us/",
    "/customer-services/",
    "/customer-services/new-connection/",
    "/customer-services/load-shedding-schedule/",
    "/customer-services/bill-payment/",
    "/customer-services/online-services/",
    "/customer-services/faqs/",
    "/safety/",
    "/media/news/",
    "/contact-us/",
    "/residential/tariff/",
    "/business/tariff/",
    "/outage/",
    "/solar/",
    "/ke-save/",
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}


def clean_text(text: str) -> str:
    """Clean and normalize scraped text."""
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line and len(line) > 2]
    return " ".join(lines)


def scrape_page(url: str) -> Dict:
    """Scrape a single page and return structured data."""
    try:
        response = requests.get(url, headers=HEADERS, timeout=15)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "lxml")

        # Remove unwanted tags
        for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "iframe"]):
            tag.decompose()

        # Extract title
        title = ""
        if soup.title:
            title = soup.title.get_text(strip=True)
        elif soup.find("h1"):
            title = soup.find("h1").get_text(strip=True)

        # Extract meta description
        meta_desc = ""
        meta = soup.find("meta", attrs={"name": "description"})
        if meta:
            meta_desc = meta.get("content", "")

        # Extract main content
        content_areas = []

        # Try main content containers
        for selector in ["main", "article", ".content", "#content", ".main-content", ".page-content"]:
            elements = soup.select(selector)
            for el in elements:
                text = clean_text(el.get_text())
                if len(text) > 100:
                    content_areas.append(text)

        # Fall back to body content
        if not content_areas:
            body = soup.find("body")
            if body:
                content_areas.append(clean_text(body.get_text()))

        # Extract headings and their associated content
        sections = []
        for heading in soup.find_all(["h1", "h2", "h3"]):
            heading_text = heading.get_text(strip=True)
            if not heading_text:
                continue
            # Get the next sibling paragraphs
            sibling_text = []
            for sibling in heading.find_next_siblings(["p", "ul", "ol", "div"])[:3]:
                text = sibling.get_text(strip=True)
                if text and len(text) > 20:
                    sibling_text.append(text)
            if sibling_text:
                sections.append(f"{heading_text}: {' '.join(sibling_text)}")

        # Extract FAQ-like content
        faqs = []
        for faq in soup.find_all(["dt", ".faq-question", ".accordion-header"]):
            question = faq.get_text(strip=True)
            answer_el = faq.find_next_sibling(["dd", ".faq-answer", ".accordion-body"])
            if answer_el:
                answer = answer_el.get_text(strip=True)
                faqs.append(f"Q: {question} A: {answer}")

        # Build combined content
        all_content = []
        if meta_desc:
            all_content.append(meta_desc)
        all_content.extend(sections[:10])
        all_content.extend(faqs[:10])
        all_content.extend(content_areas[:2])

        combined = " | ".join(filter(None, all_content))

        return {
            "url": url,
            "title": title,
            "content": combined[:4000],  # Limit content size
            "sections": sections,
            "faqs": faqs,
        }

    except requests.exceptions.RequestException as e:
        logger.warning(f"Failed to scrape {url}: {e}")
        return None
    except Exception as e:
        logger.error(f"Error parsing {url}: {e}")
        return None


def chunk_content(page_data: Dict) -> List[Dict]:
    """Split page content into manageable chunks for embedding."""
    chunks = []
    
    if not page_data:
        return chunks

    url = page_data["url"]
    title = page_data["title"]

    # Chunk by sections
    for i, section in enumerate(page_data.get("sections", [])):
        if len(section) > 50:
            chunks.append({
                "id": f"{urlparse(url).path.replace('/', '_')}_{i}_section",
                "text": f"{title} - {section}",
                "metadata": {
                    "url": url,
                    "title": title,
                    "type": "section",
                    "chunk_index": i,
                },
            })

    # Chunk by FAQs
    for i, faq in enumerate(page_data.get("faqs", [])):
        chunks.append({
            "id": f"{urlparse(url).path.replace('/', '_')}_{i}_faq",
            "text": f"{title} FAQ - {faq}",
            "metadata": {
                "url": url,
                "title": title,
                "type": "faq",
                "chunk_index": i,
            },
        })

    # Main content chunk (if no sections/faqs)
    if not chunks and page_data.get("content"):
        content = page_data["content"]
        # Split into ~500 char chunks
        words = content.split()
        chunk_size = 100  # words
        for i in range(0, len(words), chunk_size):
            chunk_text = " ".join(words[i : i + chunk_size])
            if len(chunk_text) > 50:
                chunks.append({
                    "id": f"{urlparse(url).path.replace('/', '_')}_{i}_content",
                    "text": f"{title}: {chunk_text}",
                    "metadata": {
                        "url": url,
                        "title": title,
                        "type": "content",
                        "chunk_index": i,
                    },
                })

    return chunks


def scrape_ke_website() -> List[Dict]:
    """Main function to scrape all KE pages and return chunks."""
    all_chunks = []
    scraped_urls = set()

    logger.info("Starting K-Electric website scrape...")

    for path in TARGET_PATHS:
        url = urljoin(BASE_URL, path)
        if url in scraped_urls:
            continue
        scraped_urls.add(url)

        logger.info(f"Scraping: {url}")
        page_data = scrape_page(url)

        if page_data:
            chunks = chunk_content(page_data)
            all_chunks.extend(chunks)
            logger.info(f"  -> {len(chunks)} chunks extracted")

        time.sleep(1)  # Polite delay

    # Add hardcoded KE knowledge base facts
    all_chunks.extend(get_static_knowledge())

    logger.info(f"Total chunks collected: {len(all_chunks)}")
    return all_chunks


def get_static_knowledge() -> List[Dict]:
    """Static knowledge base with essential K-Electric information."""
    knowledge = [
        {
            "id": "ke_static_helpline",
            "text": "K-Electric helpline and contact numbers: Main helpline is 118. Customer care number is 0800-00118. WhatsApp number is 0311-1118000. Email is customer.services@ke.com.pk. You can also contact through the KE website at ke.com.pk.",
            "metadata": {"url": BASE_URL, "title": "Contact Information", "type": "static"},
        },
        {
            "id": "ke_static_billing",
            "text": "K-Electric bill payment options: Pay online at ke.com.pk, through mobile banking (Easypaisa, JazzCash, UBL Omni), at any bank branch, at franchises, or through KE app. Bill complaints can be submitted at 118. Duplicate bill can be obtained from website or app.",
            "metadata": {"url": BASE_URL, "title": "Bill Payment", "type": "static"},
        },
        {
            "id": "ke_static_new_connection",
            "text": "K-Electric new electricity connection process: Apply online at ke.com.pk/new-connection or visit nearest KE franchise. Documents required: CNIC copy, property ownership proof or tenancy agreement, site plan. Residential single phase connection takes 15 working days. Three phase connection takes 21 working days.",
            "metadata": {"url": BASE_URL, "title": "New Connection", "type": "static"},
        },
        {
            "id": "ke_static_loadshedding",
            "text": "K-Electric load shedding schedule: Check current load shedding schedule at ke.com.pk/load-shedding or call 118. Schedule is available area-wise. Unscheduled outages can be reported at 118. Emergency fault reporting also at 118.",
            "metadata": {"url": BASE_URL, "title": "Load Shedding", "type": "static"},
        },
        {
            "id": "ke_static_tariff",
            "text": "K-Electric electricity tariff categories: Residential (A-1 tariff for domestic use), Commercial (B tariff for shops/offices), Industrial (C tariff for factories), Agricultural (D tariff). Tariff rates are set by NEPRA. Current tariff schedule available at ke.com.pk/tariff.",
            "metadata": {"url": BASE_URL, "title": "Tariff Information", "type": "static"},
        },
        {
            "id": "ke_static_complaint",
            "text": "K-Electric complaint registration: Call 118 for billing, power outage, meter issues, or any service complaint. Online complaint at ke.com.pk. Complaint reference number is provided. Complaints are resolved within 3-7 working days. Escalation to NEPRA possible if unresolved.",
            "metadata": {"url": BASE_URL, "title": "Complaints", "type": "static"},
        },
        {
            "id": "ke_static_solar",
            "text": "K-Electric solar net metering: KE offers net metering for solar panel users. Apply at ke.com.pk/solar. Export surplus electricity to KE grid and get credit on bill. Minimum solar system size 1kW. Technical inspection required. Processing time 45 days after complete documents.",
            "metadata": {"url": BASE_URL, "title": "Solar Net Metering", "type": "static"},
        },
        {
            "id": "ke_static_safety",
            "text": "K-Electric safety guidelines: Do not touch fallen power lines, call 118 immediately. Keep distance from transformers and electrical equipment. Do not fly kites near power lines. Report any electrical hazard to 118. Illegal connections (kunda) are dangerous and illegal.",
            "metadata": {"url": BASE_URL, "title": "Safety", "type": "static"},
        },
        {
            "id": "ke_static_outage_report",
            "text": "K-Electric power outage reporting: Report power outage by calling 118. Use KE app to report outage. WhatsApp 0311-1118000. Outage tracker available on ke.com.pk. Scheduled maintenance outages are announced in advance. Fault restoration time varies by nature of fault.",
            "metadata": {"url": BASE_URL, "title": "Outage Reporting", "type": "static"},
        },
        {
            "id": "ke_static_meter",
            "text": "K-Electric meter related services: Meter reading dispute: call 118 or visit franchise. Defective meter replacement: apply at 118 or online. Meter shifting: apply online or at franchise. Meter tampering is illegal. Smart meters being deployed across Karachi for accurate billing.",
            "metadata": {"url": BASE_URL, "title": "Meter Services", "type": "static"},
        },
        {
            "id": "ke_static_about",
            "text": "About K-Electric: K-Electric is the only vertically integrated power utility in Pakistan serving Karachi, Karachi district, and surrounding areas. It generates, transmits, and distributes electricity. Serves over 2.5 million customers. Head office in Karachi. Previously known as KESC (Karachi Electric Supply Corporation). Privatized in 2005.",
            "metadata": {"url": BASE_URL, "title": "About KE", "type": "static"},
        },
        {
            "id": "ke_static_online_services",
            "text": "K-Electric online self-service portal: Check bill online at ke.com.pk. Download duplicate bill. Register meter reading complaint. Apply for new connection. Track complaint status. Update contact information. View payment history. Apply for net metering. All services available 24/7 at ke.com.pk.",
            "metadata": {"url": BASE_URL, "title": "Online Services", "type": "static"},
        },
    ]
    return knowledge


if __name__ == "__main__":
    chunks = scrape_ke_website()
    print(f"\nTotal chunks: {len(chunks)}")
    for chunk in chunks[:3]:
        print(f"\nID: {chunk['id']}")
        print(f"Text: {chunk['text'][:200]}...")

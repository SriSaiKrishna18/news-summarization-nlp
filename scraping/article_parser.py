"""
Article Parser — Uses newspaper3k to extract full article text, metadata,
and summaries from URLs. Implements priority-based summary extraction.
"""

import os
import sys
import logging
import hashlib
from datetime import datetime, timezone
from typing import Dict, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils import extract_first_n_sentences, clean_text, word_count


def parse_article(url: str, source: str = "unknown",
                  category: str = "general") -> Optional[Dict]:
    """
    Parse a single article URL using newspaper3k.

    Returns a dict with article text, metadata, and extracted summary,
    or None if parsing fails.
    """
    try:
        from newspaper import Article, Config

        config = Config()
        config.browser_user_agent = (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36"
        )
        config.request_timeout = 20
        config.fetch_images = False
        config.memoize_articles = False

        article = Article(url, config=config)
        article.download()
        article.parse()
        article.nlp()  # Extracts keywords and summary

        # Get article text
        text = article.text.strip()
        if not text or word_count(text) < 50:
            logger.debug(f"Article too short or empty: {url}")
            return None

        # Clean text
        text = clean_text(text)

        # Priority-based summary extraction
        summary = _extract_best_summary(article)

        return {
            "url": url,
            "source": source,
            "category": category,
            "title": article.title or "",
            "article_text": text,
            "summary": summary,
            "author": ", ".join(article.authors) if article.authors else "",
            "publish_date": (
                article.publish_date.isoformat()
                if article.publish_date else ""
            ),
            "word_count": word_count(text),
            "summary_word_count": word_count(summary),
            "keywords": article.keywords[:10] if article.keywords else [],
            "meta_description": article.meta_description or "",
            "scraped_at": datetime.now(timezone.utc).isoformat(),
            "content_hash": hashlib.md5(text.encode()).hexdigest(),
        }

    except Exception as e:
        logger.warning(f"Failed to parse {url}: {e}")
        return None


def _extract_best_summary(article) -> str:
    """
    Extract the best available summary using priority:
    1. Meta description (if ≥80 chars)
    2. newspaper3k extracted summary (if ≥50 chars)
    3. First 3 sentences as fallback
    """
    # Priority 1: Meta description
    meta_desc = (article.meta_description or "").strip()
    meta_desc = clean_text(meta_desc)
    if meta_desc and len(meta_desc) > 80:
        return meta_desc

    # Priority 2: newspaper3k NLP summary
    nlp_summary = (article.summary or "").strip()
    nlp_summary = clean_text(nlp_summary)
    if nlp_summary and len(nlp_summary) > 50:
        return nlp_summary

    # Priority 3: Lead-3 (first 3 sentences)
    return extract_first_n_sentences(article.text, n=3)


def parse_articles_from_rss(rss_articles: list,
                            max_articles: Optional[int] = None) -> list:
    """
    Take RSS-scraped article metadata (with URLs) and fetch full article text.

    Args:
        rss_articles: List of dicts from rss_scraper with 'url', 'source', etc.
        max_articles: Optional limit on number of articles to parse.

    Returns:
        List of fully parsed article dicts.
    """
    import time
    from scraping.config import RATE_LIMIT_SECONDS

    parsed = []
    total = len(rss_articles)
    if max_articles:
        rss_articles = rss_articles[:max_articles]
        total = len(rss_articles)

    logger.info(f"Parsing {total} article URLs via newspaper3k...")

    for i, rss_item in enumerate(rss_articles):
        url = rss_item.get("url", "")
        source = rss_item.get("source", "unknown")
        category = rss_item.get("category", "general")

        if i % 50 == 0 and i > 0:
            logger.info(f"  Progress: {i}/{total} ({len(parsed)} parsed)")

        article = parse_article(url, source=source, category=category)
        if article:
            # Merge RSS-level metadata
            article["rss_summary"] = rss_item.get("rss_summary", "")
            article["rss_title"] = rss_item.get("title", "")

            # Use RSS summary if it's better than parsed summary
            rss_sum = rss_item.get("rss_summary", "").strip()
            if rss_sum and len(rss_sum) > len(article.get("summary", "")):
                article["summary"] = clean_text(rss_sum)
                article["summary_word_count"] = word_count(article["summary"])

            parsed.append(article)

        time.sleep(RATE_LIMIT_SECONDS)

    logger.info(f"Parsing complete: {len(parsed)}/{total} articles successfully parsed")
    return parsed


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Parse article URLs")
    parser.add_argument("--url", type=str, help="Single URL to parse")
    parser.add_argument("--source", type=str, default="unknown")
    args = parser.parse_args()

    if args.url:
        result = parse_article(args.url, source=args.source)
        if result:
            print(f"\nTitle: {result['title']}")
            print(f"Words: {result['word_count']}")
            print(f"Summary ({result['summary_word_count']} words): {result['summary'][:200]}...")
        else:
            print("Failed to parse article")

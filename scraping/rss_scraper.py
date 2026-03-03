"""
RSS Feed Scraper — Collects articles from 15+ sources using feedparser.
Features: rate limiting, retry with exponential backoff, user-agent rotation.
"""

import os
import sys
import json
import time
import random
import logging
import hashlib
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any
from pathlib import Path

import feedparser
import requests

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scraping.config import (
    RSS_FEEDS, SOURCE_CATEGORIES, RATE_LIMIT_SECONDS,
    MAX_RETRIES, BACKOFF_FACTOR, REQUEST_TIMEOUT,
    USER_AGENTS, RAW_DATA_DIR,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


class RSSscraper:
    """Scrapes articles from RSS feeds across multiple news sources."""

    def __init__(self, output_dir: str = RAW_DATA_DIR):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.seen_urls: set = set()
        self.session = requests.Session()
        self.stats = {"total_feeds": 0, "total_entries": 0, "saved": 0, "skipped": 0}

    def _get_user_agent(self) -> str:
        return random.choice(USER_AGENTS)

    def _fetch_feed(self, feed_url: str) -> Optional[feedparser.FeedParserDict]:
        """Fetch and parse an RSS feed with retry logic."""
        for attempt in range(MAX_RETRIES):
            try:
                headers = {"User-Agent": self._get_user_agent()}
                response = self.session.get(
                    feed_url, headers=headers, timeout=REQUEST_TIMEOUT
                )
                response.raise_for_status()
                feed = feedparser.parse(response.content)

                if feed.bozo and not feed.entries:
                    logger.warning(f"  Malformed feed: {feed_url}")
                    return None
                return feed

            except requests.RequestException as e:
                wait = BACKOFF_FACTOR ** attempt
                logger.warning(f"  Retry {attempt + 1}/{MAX_RETRIES} for {feed_url}: {e}")
                time.sleep(wait)

        logger.error(f"  Failed after {MAX_RETRIES} retries: {feed_url}")
        return None

    def _extract_entry(self, entry: Any, source: str) -> Optional[Dict]:
        """Extract structured data from a single RSS entry."""
        url = entry.get("link", "")
        if not url or url in self.seen_urls:
            return None

        # Extract basic fields
        title = entry.get("title", "").strip()
        if not title:
            return None

        # Summary / description from RSS
        summary = ""
        if "summary" in entry:
            summary = entry.summary.strip()
        elif "description" in entry:
            summary = entry.description.strip()

        # Clean HTML from summary
        import re
        summary = re.sub(r"<[^>]+>", "", summary).strip()

        # Publish date
        publish_date = ""
        if "published_parsed" in entry and entry.published_parsed:
            try:
                publish_date = datetime(*entry.published_parsed[:6]).isoformat()
            except (TypeError, ValueError):
                pass
        elif "updated_parsed" in entry and entry.updated_parsed:
            try:
                publish_date = datetime(*entry.updated_parsed[:6]).isoformat()
            except (TypeError, ValueError):
                pass

        # Author
        author = entry.get("author", "")

        # Category from entry tags
        entry_categories = []
        if "tags" in entry:
            entry_categories = [t.get("term", "") for t in entry.tags if t.get("term")]

        self.seen_urls.add(url)

        return {
            "url": url,
            "source": source,
            "category": SOURCE_CATEGORIES.get(source, "general"),
            "entry_categories": entry_categories,
            "title": title,
            "rss_summary": summary,
            "author": author,
            "publish_date": publish_date,
            "scraped_at": datetime.now(timezone.utc).isoformat(),
            "content_hash": hashlib.md5(f"{title}{summary}".encode()).hexdigest(),
        }

    def scrape_source(self, source: str, feed_urls: List[str]) -> List[Dict]:
        """Scrape all feeds for a single source."""
        articles = []
        for feed_url in feed_urls:
            logger.info(f"  Fetching: {feed_url}")
            feed = self._fetch_feed(feed_url)
            if not feed:
                continue

            self.stats["total_feeds"] += 1
            for entry in feed.entries:
                self.stats["total_entries"] += 1
                article = self._extract_entry(entry, source)
                if article:
                    articles.append(article)
                    self.stats["saved"] += 1
                else:
                    self.stats["skipped"] += 1

            # Rate limit between feeds
            time.sleep(RATE_LIMIT_SECONDS)

        return articles

    def scrape_all(self, sources: Optional[List[str]] = None) -> List[Dict]:
        """
        Scrape all configured sources (or a subset).

        Args:
            sources: Optional list of source names to scrape. If None, scrapes all.

        Returns:
            List of article dicts
        """
        all_articles = []
        target_sources = sources or list(RSS_FEEDS.keys())

        logger.info(f"Starting RSS scrape for {len(target_sources)} sources...")

        for source in target_sources:
            if source not in RSS_FEEDS:
                logger.warning(f"Unknown source: {source}, skipping")
                continue

            feed_urls = RSS_FEEDS[source]
            logger.info(f"[{source.upper()}] — {len(feed_urls)} feeds")

            source_articles = self.scrape_source(source, feed_urls)
            all_articles.extend(source_articles)

            logger.info(f"  → Collected {len(source_articles)} entries from {source}")

        logger.info(f"\n{'='*50}")
        logger.info(f"RSS Scrape Complete!")
        logger.info(f"  Feeds processed : {self.stats['total_feeds']}")
        logger.info(f"  Entries found   : {self.stats['total_entries']}")
        logger.info(f"  Articles saved  : {self.stats['saved']}")
        logger.info(f"  Duplicates      : {self.stats['skipped']}")
        logger.info(f"{'='*50}\n")

        return all_articles

    def save(self, articles: List[Dict], filename: str = "rss_articles.json"):
        """Save collected articles to JSON."""
        output_path = self.output_dir / filename
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(articles, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved {len(articles)} articles to {output_path}")
        return output_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RSS Feed Scraper")
    parser.add_argument(
        "--sources", nargs="+", default=None,
        help="Source names to scrape (e.g., bbc reuters techcrunch). Default: all"
    )
    parser.add_argument(
        "--output", default="rss_articles.json",
        help="Output filename (saved in data/raw/)"
    )
    args = parser.parse_args()

    scraper = RSSscraper()
    articles = scraper.scrape_all(sources=args.sources)
    scraper.save(articles, filename=args.output)

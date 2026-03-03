"""
Scraping Pipeline — End-to-end orchestrator: RSS feeds → full article parsing → dedup → save.
This is the main entry point for data collection (Phase 1).
"""

import os
import sys
import json
import logging
import argparse
from pathlib import Path
from datetime import datetime, timezone
from typing import List, Optional

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scraping.config import RSS_FEEDS, RAW_DATA_DIR
from scraping.rss_scraper import RSSscraper
from scraping.article_parser import parse_articles_from_rss

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


class ScrapingPipeline:
    """
    End-to-end scraping pipeline:
    1. Collect RSS entries → metadata (URLs, titles, RSS summaries)
    2. Parse full article text via newspaper3k
    3. Deduplicate by content hash
    4. Save to JSON
    """

    def __init__(self, output_dir: str = RAW_DATA_DIR):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        sources: Optional[List[str]] = None,
        max_per_source: Optional[int] = None,
        skip_full_parse: bool = False,
    ) -> str:
        """
        Run the full scraping pipeline.

        Args:
            sources: Source names to scrape (default: all configured)
            max_per_source: Limit articles per source (for testing)
            skip_full_parse: If True, save RSS metadata only (no newspaper3k)

        Returns:
            Path to saved output file
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # ── Step 1: RSS collection ──
        logger.info("=" * 60)
        logger.info("STEP 1: Collecting RSS feed entries")
        logger.info("=" * 60)

        rss_scraper = RSSscraper(output_dir=str(self.output_dir))
        rss_articles = rss_scraper.scrape_all(sources=sources)

        # Save RSS results
        rss_path = rss_scraper.save(rss_articles, f"rss_raw_{timestamp}.json")
        logger.info(f"RSS entries collected: {len(rss_articles)}")

        if skip_full_parse:
            logger.info("Skipping full article parsing (--skip-full-parse)")
            return str(rss_path)

        # ── Step 2: Full article parsing ──
        logger.info("\n" + "=" * 60)
        logger.info("STEP 2: Parsing full article text via newspaper3k")
        logger.info("=" * 60)

        if max_per_source:
            # Limit per source
            from collections import defaultdict
            by_source = defaultdict(list)
            for a in rss_articles:
                by_source[a["source"]].append(a)
            limited = []
            for source_name, items in by_source.items():
                limited.extend(items[:max_per_source])
            rss_articles = limited
            logger.info(f"Limited to {max_per_source} per source → {len(rss_articles)} total")

        parsed_articles = parse_articles_from_rss(rss_articles)
        logger.info(f"Articles successfully parsed: {len(parsed_articles)}")

        # ── Step 3: Deduplication ──
        logger.info("\n" + "=" * 60)
        logger.info("STEP 3: Deduplicating by content hash")
        logger.info("=" * 60)

        seen_hashes = set()
        unique_articles = []
        for article in parsed_articles:
            h = article.get("content_hash", "")
            if h and h not in seen_hashes:
                seen_hashes.add(h)
                unique_articles.append(article)

        dupes = len(parsed_articles) - len(unique_articles)
        logger.info(f"Removed {dupes} duplicates → {len(unique_articles)} unique articles")

        # ── Step 4: Save ──
        output_file = self.output_dir / f"articles_{timestamp}.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(unique_articles, f, indent=2, ensure_ascii=False)

        logger.info(f"\nSaved {len(unique_articles)} articles to {output_file}")

        # ── Summary ──
        logger.info("\n" + "=" * 60)
        logger.info("PIPELINE SUMMARY")
        logger.info("=" * 60)
        logger.info(f"  RSS entries collected  : {rss_scraper.stats['saved']}")
        logger.info(f"  Articles parsed        : {len(parsed_articles)}")
        logger.info(f"  Duplicates removed     : {dupes}")
        logger.info(f"  Final unique articles  : {len(unique_articles)}")
        logger.info(f"  Output file            : {output_file}")

        # Source breakdown
        from collections import Counter
        source_counts = Counter(a["source"] for a in unique_articles)
        logger.info(f"\n  Per-source breakdown:")
        for src, cnt in source_counts.most_common():
            logger.info(f"    {src:20s} : {cnt}")

        return str(output_file)


def main():
    parser = argparse.ArgumentParser(
        description="News Article Scraping Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Scrape all sources (full pipeline)
  python scraping/pipeline.py

  # Scrape specific sources only
  python scraping/pipeline.py --sources bbc reuters techcrunch

  # Quick test: RSS only, no full parsing
  python scraping/pipeline.py --sources bbc --skip-full-parse

  # Limit to 10 articles per source (for testing)
  python scraping/pipeline.py --sources bbc guardian --limit 10
        """,
    )
    parser.add_argument(
        "--sources", nargs="+", default=None,
        help=f"Sources to scrape. Available: {', '.join(RSS_FEEDS.keys())}",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Max articles per source (for testing)",
    )
    parser.add_argument(
        "--skip-full-parse", action="store_true",
        help="Only collect RSS metadata, skip newspaper3k parsing",
    )
    parser.add_argument(
        "--output-dir", type=str, default=RAW_DATA_DIR,
        help=f"Output directory (default: {RAW_DATA_DIR})",
    )
    args = parser.parse_args()

    pipeline = ScrapingPipeline(output_dir=args.output_dir)
    pipeline.run(
        sources=args.sources,
        max_per_source=args.limit,
        skip_full_parse=args.skip_full_parse,
    )


if __name__ == "__main__":
    main()

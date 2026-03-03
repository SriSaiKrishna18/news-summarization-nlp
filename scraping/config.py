"""
Scraping configuration — source URLs, RSS feeds, rate limits, and user-agent rotation.
Separated from training config (models/t5_finetuning/config.yaml) to avoid overlap.
"""

# ──────────────────────────────────────────────
# RSS Feed Sources (Primary — cleanest structured data)
# ──────────────────────────────────────────────

RSS_FEEDS = {
    # ── General News ──
    "bbc": [
        "http://feeds.bbci.co.uk/news/rss.xml",
        "http://feeds.bbci.co.uk/news/world/rss.xml",
        "http://feeds.bbci.co.uk/news/technology/rss.xml",
        "http://feeds.bbci.co.uk/news/business/rss.xml",
        "http://feeds.bbci.co.uk/news/science_and_environment/rss.xml",
    ],
    "reuters": [
        "https://www.reutersagency.com/feed/?best-topics=business-finance&post_type=best",
        "https://www.reutersagency.com/feed/?best-topics=tech&post_type=best",
    ],
    "ap_news": [
        "https://rsshub.app/apnews/topics/apf-topnews",
    ],
    "guardian": [
        "https://www.theguardian.com/world/rss",
        "https://www.theguardian.com/uk/technology/rss",
        "https://www.theguardian.com/science/rss",
        "https://www.theguardian.com/uk/business/rss",
    ],
    "npr": [
        "https://feeds.npr.org/1001/rss.xml",  # News
        "https://feeds.npr.org/1014/rss.xml",   # Politics
        "https://feeds.npr.org/1019/rss.xml",   # Technology
    ],

    # ── Tech & Science ──
    "techcrunch": [
        "https://techcrunch.com/feed/",
    ],
    "wired": [
        "https://www.wired.com/feed/rss",
    ],
    "ars_technica": [
        "https://feeds.arstechnica.com/arstechnica/index",
    ],

    # ── Business ──
    "forbes": [
        "https://www.forbes.com/innovation/feed2",
        "https://www.forbes.com/business/feed2",
    ],

    # ── Politics ──
    "politico": [
        "https://rss.politico.com/politics-news.xml",
    ],
    "the_hill": [
        "https://thehill.com/feed/",
    ],

    # ── Health ──
    "who_news": [
        "https://www.who.int/rss-feeds/news-english.xml",
    ],

    # ── Sports ──
    "espn": [
        "https://www.espn.com/espn/rss/news",
    ],

    # ── International ──
    "al_jazeera": [
        "https://www.aljazeera.com/xml/rss/all.xml",
    ],
    "dw": [
        "https://rss.dw.com/rdf/rss-en-all",
    ],
    "france24": [
        "https://www.france24.com/en/rss",
    ],
}

# ──────────────────────────────────────────────
# Source → Category Mapping
# ──────────────────────────────────────────────

SOURCE_CATEGORIES = {
    "bbc": "general",
    "reuters": "general",
    "ap_news": "general",
    "guardian": "general",
    "npr": "general",
    "techcrunch": "tech",
    "wired": "tech",
    "ars_technica": "tech",
    "forbes": "business",
    "politico": "politics",
    "the_hill": "politics",
    "who_news": "health",
    "espn": "sports",
    "al_jazeera": "international",
    "dw": "international",
    "france24": "international",
}

# ──────────────────────────────────────────────
# Rate Limiting & Request Config
# ──────────────────────────────────────────────

RATE_LIMIT_SECONDS = 1.5        # Delay between requests per domain
MAX_RETRIES = 3                 # Retry count with exponential backoff
BACKOFF_FACTOR = 2.0            # Exponential backoff multiplier
REQUEST_TIMEOUT = 30            # Seconds

# ──────────────────────────────────────────────
# User-Agent Rotation Pool
# ──────────────────────────────────────────────

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_4_1) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4.1 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64; rv:125.0) Gecko/20100101 Firefox/125.0",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36 Edg/124.0.0.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_4_1) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
]

# ──────────────────────────────────────────────
# Data Storage Paths
# ──────────────────────────────────────────────

RAW_DATA_DIR = "data/raw"
PROCESSED_DATA_DIR = "data/processed"
EDA_OUTPUT_DIR = "data/eda"

# ──────────────────────────────────────────────
# Collection Targets
# ──────────────────────────────────────────────

TARGET_RAW_ARTICLES = 120_000
TARGET_AFTER_DEDUP = 90_000
TARGET_AFTER_CLEANING = 70_000
TRAIN_SPLIT_RATIO = 0.857       # ~60K of 70K
VAL_SPLIT_RATIO = 0.071         # ~5K
TEST_SPLIT_RATIO = 0.071        # ~5K

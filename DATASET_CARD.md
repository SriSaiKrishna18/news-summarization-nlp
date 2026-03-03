# Dataset Card: Custom News Summarization Dataset

## Dataset Summary

A custom-built English news article–summary dataset scraped from 15+ major
news outlets covering 7+ domains. Designed for training abstractive
summarization models.

## Dataset Details

| Property | Value |
|---|---|
| Language | English |
| Total pairs (target) | ~65,000–75,000 |
| Training split | ~60,000 |
| Validation split | ~5,000 |
| Test split | ~5,000 |
| Sources | 15+ (BBC, Reuters, Guardian, TechCrunch, ESPN, etc.) |
| Categories | 7+ (general, tech, business, politics, health, sports, international) |

## Fields

| Column | Type | Description |
|---|---|---|
| `article_text` | string | Full article body text |
| `summary` | string | Article summary (meta description / RSS / Lead-3) |
| `input_text` | string | T5-formatted input (`"summarize: {article}"`) |
| `target_text` | string | Summary used as target for training |
| `title` | string | Article headline |
| `source` | string | News outlet name |
| `category` | string | Domain category |
| `word_count` | int | Article word count |
| `summary_word_count` | int | Summary word count |
| `compression_ratio` | float | Summary words / article words |

## Data Collection

- **RSS feeds**: Primary collection method using `feedparser`
- **Article parsing**: Full text extracted via `newspaper3k`
- **Summary sources**: Meta descriptions, RSS descriptions, Lead-3 fallback
- **Ethics**: All sources scraped respecting `robots.txt`, with rate limiting

## Cleaning Pipeline

1. Language detection (English only)
2. Near-duplicate removal (MinHash LSH, threshold=0.8)
3. Length filtering (articles: 150–2000 words, summaries: 20–150 words)
4. Quality filters (boilerplate, special chars, truncation detection)
5. Text normalization (Unicode, HTML entities, whitespace)
6. Content safety (spam/clickbait keyword filter)
7. Final validation (compression ratio 0.05–0.40, non-identical pairs)

## Dataset Statistics

Fill in after data collection:

| Metric | Value |
|---|---|
| Mean article words | TBD |
| Mean summary words | TBD |
| Median compression ratio | TBD |
| Novel bigram ratio | TBD |
| Avg Flesch-Kincaid grade | TBD |

## Limitations

- Summaries are mostly extractive (meta descriptions, lead sentences)
- Domain balance depends on RSS feed availability
- Time-sensitive content may become outdated
- English only

## License

Data scraped from publicly available RSS feeds. Individual article copyrights
belong to their respective publishers. This dataset is for research and
educational purposes only.

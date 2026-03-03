"""
Enhancement 4 — Temporal Story Evolution.
Tracks how a news story evolves over time with change detection,
semantic drift analysis, and interactive timeline generation.
"""

import logging
from datetime import datetime
from typing import List, Dict, Callable, Optional

import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TimelineBuilder:
    """Builds temporal narrative timelines from date-sorted articles."""

    def __init__(self, embedder_name: str = "all-MiniLM-L6-v2"):
        self.embedder_name = embedder_name
        self.embedder = None
        self.nlp = None

    def _load(self):
        if self.embedder is not None:
            return
        from sentence_transformers import SentenceTransformer
        self.embedder = SentenceTransformer(self.embedder_name)

        import spacy
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
            self.nlp = spacy.load("en_core_web_sm")

    def _extract_key_facts(self, text: str) -> dict:
        """Extract named entities and numbers from text."""
        self._load()
        doc = self.nlp(text[:2000])
        return {
            "people": list(set(ent.text for ent in doc.ents if ent.label_ == "PERSON")),
            "organizations": list(set(ent.text for ent in doc.ents if ent.label_ == "ORG")),
            "locations": list(set(ent.text for ent in doc.ents if ent.label_ == "GPE")),
            "numbers": list(set(ent.text for ent in doc.ents
                               if ent.label_ in ["CARDINAL", "MONEY", "PERCENT"])),
            "dates": list(set(ent.text for ent in doc.ents if ent.label_ == "DATE")),
        }

    def _detect_changes(self, facts_a: dict, facts_b: dict,
                        summary_a: str, summary_b: str) -> dict:
        """Detect factual and semantic changes between two time points."""
        from sklearn.metrics.pairwise import cosine_similarity

        self._load()
        changes = {}

        # Numerical changes
        nums_a = set(facts_a.get("numbers", []))
        nums_b = set(facts_b.get("numbers", []))
        if nums_b - nums_a or nums_a - nums_b:
            changes["numerical_changes"] = {
                "new": list(nums_b - nums_a),
                "removed": list(nums_a - nums_b),
            }

        # New entities
        for etype in ["people", "organizations", "locations"]:
            new = set(facts_b.get(etype, [])) - set(facts_a.get(etype, []))
            if new:
                changes[f"new_{etype}"] = list(new)

        # Semantic drift
        emb_a = self.embedder.encode([summary_a])
        emb_b = self.embedder.encode([summary_b])
        sim = float(cosine_similarity(emb_a, emb_b)[0][0])
        changes["semantic_drift"] = round(1.0 - sim, 3)
        changes["narrative_shifted"] = sim < 0.70

        return changes

    def build_timeline(self, articles: List[dict],
                       summarizer_fn: Callable) -> dict:
        """
        Build a temporal timeline from articles.

        Args:
            articles: list of {"text", "title", "source", "publish_date" (YYYY-MM-DD)}
            summarizer_fn: callable(text) -> summary string

        Returns:
            Timeline dict with events, changes, and narrative arc
        """
        from sklearn.metrics.pairwise import cosine_similarity
        self._load()

        # Sort by date
        articles_sorted = sorted(
            articles,
            key=lambda x: x.get("publish_date", "2000-01-01"),
        )

        timeline_events = []
        prev_summary = None
        prev_facts = None

        for i, article in enumerate(articles_sorted):
            summary = summarizer_fn(article["text"])
            facts = self._extract_key_facts(article["text"])

            event = {
                "date": article.get("publish_date", "unknown"),
                "source": article.get("source", "unknown"),
                "title": article.get("title", ""),
                "summary": summary,
                "key_facts": facts,
                "event_index": i,
            }

            if prev_summary and prev_facts:
                changes = self._detect_changes(prev_facts, facts, prev_summary, summary)
                event["changes_from_previous"] = changes
                event["is_major_development"] = (
                    changes.get("semantic_drift", 0) > 0.3
                    or bool(changes.get("numerical_changes"))
                    or changes.get("narrative_shifted", False)
                )
            else:
                event["changes_from_previous"] = {}
                event["is_major_development"] = True

            timeline_events.append(event)
            prev_summary = summary
            prev_facts = facts

        # Narrative arc
        first = timeline_events[0]["summary"]
        last = timeline_events[-1]["summary"]
        major_count = sum(1 for e in timeline_events if e.get("is_major_development"))

        emb_first = self.embedder.encode([first])
        emb_last = self.embedder.encode([last])
        overall_drift = 1.0 - float(cosine_similarity(emb_first, emb_last)[0][0])

        return {
            "topic": articles_sorted[0].get("title", ""),
            "date_range": {
                "start": articles_sorted[0].get("publish_date", ""),
                "end": articles_sorted[-1].get("publish_date", ""),
            },
            "total_articles": len(articles),
            "major_developments": major_count,
            "timeline": timeline_events,
            "opening_narrative": first,
            "closing_narrative": last,
            "overall_semantic_drift": round(overall_drift, 3),
        }


class TemporalScraper:
    """Scrapes articles on specified topics across a date range."""

    TOPIC_QUERIES = {
        "climate": ["climate change", "global warming", "climate bill"],
        "ai": ["artificial intelligence", "machine learning", "AI regulation"],
        "economy": ["inflation", "interest rate", "economic growth", "GDP"],
    }

    def scrape_topic_over_time(self, topic: str, articles: List[dict]) -> List[dict]:
        """Filter existing scraped articles by topic keywords."""
        queries = self.TOPIC_QUERIES.get(topic, [topic])
        matched = []

        for article in articles:
            text = (article.get("title", "") + " " + article.get("text", "")).lower()
            if any(q.lower() in text for q in queries):
                matched.append(article)

        return sorted(matched, key=lambda x: x.get("publish_date", ""))


if __name__ == "__main__":
    builder = TimelineBuilder()

    articles = [
        {
            "text": "Climate bill introduced with $500B budget and bipartisan support.",
            "title": "Climate Bill Introduced",
            "source": "Reuters",
            "publish_date": "2026-02-01",
        },
        {
            "text": "Climate bill faces opposition from oil-state senators. Budget revised to $420B.",
            "title": "Climate Bill Faces Opposition",
            "source": "BBC",
            "publish_date": "2026-02-08",
        },
    ]

    timeline = builder.build_timeline(articles, summarizer_fn=lambda t: t[:100])
    print(f"Timeline: {timeline['topic']}")
    for event in timeline["timeline"]:
        print(f"  {event['date']}: {event['title']}")
        if event.get("changes_from_previous"):
            print(f"    Changes: {event['changes_from_previous']}")

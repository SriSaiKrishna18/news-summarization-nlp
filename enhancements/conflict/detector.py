"""
Enhancement 2 — Cross-Source Conflict Detection.
Detects agreements, contradictions, and unique claims across
multiple articles about the same news event.
"""

import logging
from typing import List, Dict, Optional
from itertools import combinations

import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EventClusterer:
    """Groups articles about the same event using semantic similarity."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None

    def _load(self):
        if self.model is not None:
            return
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(self.model_name)

    def are_same_event(self, articles: List[str], threshold: float = 0.75) -> tuple:
        """Check if all articles are about the same event."""
        self._load()
        from sklearn.metrics.pairwise import cosine_similarity

        snippets = [a[:500] for a in articles]
        embeddings = self.model.encode(snippets)
        sim_matrix = cosine_similarity(embeddings)
        upper = sim_matrix[np.triu_indices(len(articles), k=1)]
        avg_sim = float(upper.mean()) if len(upper) > 0 else 0.0

        return avg_sim >= threshold, round(avg_sim, 3)

    def cluster_articles(self, articles: List[dict], threshold: float = 0.75) -> List[List]:
        """Group articles into event clusters."""
        self._load()
        from sklearn.metrics.pairwise import cosine_similarity

        texts = [a.get("title", "") + " " + a.get("text", "")[:300] for a in articles]
        embeddings = self.model.encode(texts)
        sim_matrix = cosine_similarity(embeddings)

        clusters = []
        assigned = set()

        for i in range(len(articles)):
            if i in assigned:
                continue
            cluster = [i]
            assigned.add(i)
            for j in range(i + 1, len(articles)):
                if j not in assigned and sim_matrix[i][j] >= threshold:
                    cluster.append(j)
                    assigned.add(j)
            clusters.append([articles[idx] for idx in cluster])

        return clusters


class ClaimExtractor:
    """Extract atomic factual claims from news articles."""

    def __init__(self):
        self.nlp = None

    def _load(self):
        if self.nlp is not None:
            return
        import spacy
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
            self.nlp = spacy.load("en_core_web_sm")

    def extract_claims(self, article_text: str, max_claims: int = 20) -> List[str]:
        """Extract factual claims (sentences with entities/numbers)."""
        import re
        self._load()

        doc = self.nlp(article_text[:3000])
        claims = []

        for sent in doc.sents:
            text = sent.text.strip()
            if len(text.split()) < 8 or text.endswith("?"):
                continue

            has_entity = any(
                ent.label_ in ["PERSON", "ORG", "GPE", "DATE", "CARDINAL", "MONEY"]
                for ent in sent.ents
            )
            has_number = bool(re.search(r"\b\d+\b", text))

            if has_entity or has_number:
                claims.append(text)

        return claims[:max_claims]


class ConflictDetector:
    """Cross-source NLI comparison for conflict detection."""

    def __init__(self, model_name: str = "cross-encoder/nli-MiniLM2-L6-H768",
                 device: int = -1):
        self.model_name = model_name
        self.device = device
        self.nli = None
        self.extractor = ClaimExtractor()

    def _load(self):
        if self.nli is not None:
            return
        from transformers import pipeline
        self.nli = pipeline(
            "text-classification",
            model=self.model_name,
            device=self.device,
        )

    def _compare_claims(self, claim_a: str, claim_b: str) -> str:
        """Compare two claims using bidirectional NLI."""
        self._load()
        try:
            result_ab = self.nli(f"{claim_a} [SEP] {claim_b}", truncation=True)
            result_ba = self.nli(f"{claim_b} [SEP] {claim_a}", truncation=True)

            label_ab = result_ab[0]["label"].upper()
            label_ba = result_ba[0]["label"].upper()

            if "CONTRADICTION" in label_ab or "CONTRADICTION" in label_ba:
                return "CONFLICT"
            elif "ENTAILMENT" in label_ab or "ENTAILMENT" in label_ba:
                return "AGREE"
            else:
                return "UNRELATED"
        except Exception as e:
            logger.warning(f"NLI comparison error: {e}")
            return "UNRELATED"

    def detect_conflicts(self, articles: List[dict]) -> dict:
        """
        Full cross-source conflict analysis.

        Args:
            articles: list of {"source": "BBC", "text": "...", "title": "..."}

        Returns:
            Structured conflict report with agreed, conflicts, unique claims
        """
        article_claims = {}
        for article in articles:
            source = article.get("source", "unknown")
            claims = self.extractor.extract_claims(article["text"])
            article_claims[source] = claims

        agreed = []
        conflicts = []
        unique = []
        sources = list(article_claims.keys())

        # Compare claim pairs across sources
        for source_a, source_b in combinations(sources, 2):
            for claim_a in article_claims[source_a]:
                for claim_b in article_claims[source_b]:
                    relation = self._compare_claims(claim_a, claim_b)

                    if relation == "AGREE":
                        agreed.append({
                            "claim": claim_a,
                            "sources": [source_a, source_b],
                        })
                    elif relation == "CONFLICT":
                        conflicts.append({
                            f"{source_a}_claim": claim_a,
                            f"{source_b}_claim": claim_b,
                            "sources": [source_a, source_b],
                        })

        # Find unique claims
        for source, claims in article_claims.items():
            other_sources = [s for s in sources if s != source]
            for claim in claims:
                is_unique = True
                for other in other_sources:
                    for other_claim in article_claims[other]:
                        if self._compare_claims(claim, other_claim) in ["AGREE", "CONFLICT"]:
                            is_unique = False
                            break
                    if not is_unique:
                        break
                if is_unique:
                    unique.append({"claim": claim, "source": source})

        # Deduplicate agreed facts
        seen = set()
        deduped_agreed = []
        for item in agreed:
            key = item["claim"][:100]
            if key not in seen:
                seen.add(key)
                deduped_agreed.append(item)

        return {
            "sources_analyzed": sources,
            "agreed_facts": deduped_agreed,
            "conflicts": conflicts,
            "unique_claims": unique,
            "conflict_score": round(
                len(conflicts) / max(len(deduped_agreed) + len(conflicts), 1), 3
            ),
        }


if __name__ == "__main__":
    articles = [
        {
            "source": "BBC",
            "title": "Major earthquake hits Turkey",
            "text": "A 7.2 magnitude earthquake struck Turkey on Feb 14. "
                    "312 people were killed and thousands displaced. "
                    "Rescue teams from 15 countries responded.",
        },
        {
            "source": "Reuters",
            "title": "Turkey earthquake death toll rises",
            "text": "A powerful 7.2 earthquake hit southeastern Turkey. "
                    "The death toll reached 289 according to officials. "
                    "Only 8 countries sent rescue teams initially.",
        },
    ]

    # Cluster check
    clusterer = EventClusterer()
    same, sim = clusterer.are_same_event([a["text"] for a in articles])
    print(f"Same event: {same} (similarity: {sim})")

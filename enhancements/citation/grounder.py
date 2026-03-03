"""
Enhancement 3 — Sentence-Level Citation Grounding.
Links each summary sentence to its source sentence(s) using semantic similarity.
"""

import logging
from typing import List, Dict

import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CitationGrounder:
    """
    Links every summary sentence to its supporting source sentence(s)
    using a sentence-transformer embedding + cosine similarity.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", top_k: int = 2):
        self.model_name = model_name
        self.top_k = top_k
        self.support_threshold = 0.55
        self.model = None

    def _load(self):
        if self.model is not None:
            return
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(self.model_name)

    def ground(self, article_text: str, summary: str) -> dict:
        """
        Ground every summary sentence to source sentences.

        Returns dict with grounded_sentences, overall_grounding_score,
        ungrounded_sentences, coverage_score.
        """
        from nltk.tokenize import sent_tokenize
        from sklearn.metrics.pairwise import cosine_similarity

        self._load()

        article_sents = [s for s in sent_tokenize(article_text) if len(s.split()) > 5]
        summary_sents = [s for s in sent_tokenize(summary) if len(s.split()) > 5]

        if not article_sents or not summary_sents:
            return {
                "grounded_sentences": [],
                "overall_grounding_score": 0.0,
                "ungrounded_sentences": summary_sents or [],
                "coverage_score": 0.0,
                "total_summary_sentences": len(summary_sents),
                "total_article_sentences": len(article_sents),
            }

        # Encode
        art_embs = self.model.encode(article_sents, convert_to_numpy=True,
                                     show_progress_bar=False)
        sum_embs = self.model.encode(summary_sents, convert_to_numpy=True,
                                     show_progress_bar=False)

        sim_matrix = cosine_similarity(sum_embs, art_embs)

        grounded_sentences = []
        cited_indices = set()

        for i, (summ_sent, sim_scores) in enumerate(zip(summary_sents, sim_matrix)):
            top_k_idx = np.argsort(sim_scores)[::-1][:self.top_k]

            citations = []
            for idx in top_k_idx:
                score = float(sim_scores[idx])
                if score >= self.support_threshold:
                    art_sent = article_sents[idx]
                    char_start = article_text.find(art_sent[:50])
                    citations.append({
                        "source_sentence": art_sent,
                        "source_sentence_index": int(idx),
                        "similarity_score": round(score, 3),
                        "char_start": char_start,
                        "char_end": char_start + len(art_sent) if char_start >= 0 else -1,
                    })
                    cited_indices.add(int(idx))

            grounding_score = float(sim_scores[top_k_idx[0]]) if citations else 0.0

            grounded_sentences.append({
                "summary_sentence": summ_sent,
                "sentence_index": i,
                "citations": citations,
                "grounding_score": round(grounding_score, 3),
                "is_grounded": grounding_score >= self.support_threshold,
            })

        grounded_count = sum(1 for s in grounded_sentences if s["is_grounded"])
        overall = grounded_count / len(grounded_sentences) if grounded_sentences else 0
        coverage = len(cited_indices) / len(article_sents) if article_sents else 0

        ungrounded = [s["summary_sentence"] for s in grounded_sentences
                      if not s["is_grounded"]]

        return {
            "grounded_sentences": grounded_sentences,
            "overall_grounding_score": round(overall, 3),
            "ungrounded_sentences": ungrounded,
            "coverage_score": round(coverage, 3),
            "total_summary_sentences": len(summary_sents),
            "total_article_sentences": len(article_sents),
        }

    def get_highlighted_article(self, article_text: str, grounding_result: dict) -> List[dict]:
        """Returns article with citation highlights for UI rendering."""
        from nltk.tokenize import sent_tokenize

        article_sents = sent_tokenize(article_text)
        cited_map = {}

        for gs in grounding_result["grounded_sentences"]:
            for cit in gs["citations"]:
                idx = cit["source_sentence_index"]
                if idx not in cited_map:
                    cited_map[idx] = []
                cited_map[idx].append(gs["sentence_index"])

        highlighted = []
        for i, sent in enumerate(article_sents):
            highlighted.append({
                "text": sent,
                "is_cited": i in cited_map,
                "cited_by_summary_sentences": cited_map.get(i, []),
                "sentence_index": i,
            })

        return highlighted


if __name__ == "__main__":
    grounder = CitationGrounder()

    article = (
        "Apple released the new iPhone 15 Pro with a titanium design. "
        "The device features the A17 Pro chip for enhanced performance. "
        "USB-C connectivity replaces the Lightning port after EU regulations. "
        "The camera system includes a new 5x optical zoom lens. "
        "Pricing starts at $999 for the base model."
    )
    summary = "Apple launched the iPhone 15 Pro with titanium build and A17 chip. The phone uses USB-C."

    result = grounder.ground(article, summary)
    print(f"Grounding score: {result['overall_grounding_score']}")
    for s in result["grounded_sentences"]:
        print(f"\n'{s['summary_sentence']}'")
        for c in s["citations"]:
            print(f"  ← '{c['source_sentence'][:60]}...' (sim: {c['similarity_score']})")

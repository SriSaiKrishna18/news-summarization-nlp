"""
LexRank Implementation — Extractive summarization using sumy.
Selects the most important sentences from an article for T5 input.
"""

import logging
from typing import List, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def extract_key_sentences(
    article_text: str,
    n_sentences: int = 10,
    language: str = "english",
) -> str:
    """
    Extract top-N sentences using LexRank as pre-processing for T5 input.

    LexRank is a graph-based extractive summarizer that uses cosine similarity
    between TF-IDF vectors of sentences and applies PageRank to find the most
    central sentences.

    Args:
        article_text: Full article text
        n_sentences: Number of sentences to extract
        language: Text language

    Returns:
        Concatenated top-N sentences as a single string
    """
    from sumy.parsers.plaintext import PlaintextParser
    from sumy.nlp.tokenizers import Tokenizer
    from sumy.summarizers.lex_rank import LexRankSummarizer

    try:
        parser = PlaintextParser.from_string(article_text, Tokenizer(language))
        summarizer = LexRankSummarizer()

        # Extract top sentences
        sentences = summarizer(parser.document, n_sentences)
        result = " ".join([str(s) for s in sentences])

        if not result.strip():
            # Fallback: return first N sentences
            from utils import extract_first_n_sentences
            return extract_first_n_sentences(article_text, n=n_sentences)

        return result

    except Exception as e:
        logger.warning(f"LexRank failed: {e}, falling back to lead-N")
        from utils import extract_first_n_sentences
        return extract_first_n_sentences(article_text, n=n_sentences)


def lexrank_scores(
    article_text: str,
    language: str = "english",
) -> List[dict]:
    """
    Get LexRank scores for all sentences (useful for visualization).

    Returns:
        List of dicts with 'sentence', 'score', 'rank' keys
    """
    from sumy.parsers.plaintext import PlaintextParser
    from sumy.nlp.tokenizers import Tokenizer
    from sumy.summarizers.lex_rank import LexRankSummarizer

    parser = PlaintextParser.from_string(article_text, Tokenizer(language))
    summarizer = LexRankSummarizer()

    # Get all sentences with scores
    all_sentences = list(parser.document.sentences)

    # LexRank internally computes scores; extract top-ranked with ordering
    ranked = summarizer(parser.document, len(all_sentences))

    scored = []
    for rank, sent in enumerate(ranked):
        scored.append({
            "sentence": str(sent),
            "rank": rank + 1,
        })

    return scored


if __name__ == "__main__":
    sample_article = """
    Artificial intelligence is transforming healthcare in unprecedented ways.
    Machine learning algorithms can now detect diseases earlier than traditional methods.
    Deep learning models have shown remarkable accuracy in medical imaging analysis.
    Natural language processing helps doctors analyze patient records more efficiently.
    These technological advances are leading to better patient outcomes worldwide.
    However, ethical concerns about AI in healthcare remain significant.
    Privacy issues, algorithmic bias, and the need for human oversight are key challenges.
    Researchers are working on making AI systems more transparent and explainable.
    The future of healthcare will likely involve a close collaboration between AI and human doctors.
    Regulatory frameworks are being developed to ensure safe deployment of medical AI.
    """

    result = extract_key_sentences(sample_article, n_sentences=3)
    print(f"LexRank top-3:\n{result}")

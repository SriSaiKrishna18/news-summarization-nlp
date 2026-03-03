"""
Semantic TextRank — Extractive ranking using sentence-transformers embeddings
and networkx PageRank. More semantically aware than LexRank.
"""

import logging
from typing import List, Optional

import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def textrank_sentences(
    sentences: List[str],
    top_n: int = 10,
    model_name: str = "all-MiniLM-L6-v2",
    alpha: float = 0.85,
) -> List[str]:
    """
    Semantic TextRank using sentence-transformer embeddings + PageRank.

    Unlike classic TextRank (which uses TF-IDF), this computes semantic
    similarity between sentences using a pre-trained embedding model.

    Args:
        sentences: List of sentences from the article
        top_n: Number of top sentences to return
        model_name: Sentence-transformer model to use
        alpha: PageRank damping factor

    Returns:
        Top-N sentences in their original order
    """
    import networkx as nx
    from sklearn.metrics.pairwise import cosine_similarity
    from sentence_transformers import SentenceTransformer

    if len(sentences) <= top_n:
        return sentences

    # Encode sentences
    model = SentenceTransformer(model_name)
    embeddings = model.encode(sentences, show_progress_bar=False)

    # Build similarity matrix
    sim_matrix = cosine_similarity(embeddings)

    # Zero the diagonal (no self-loops)
    np.fill_diagonal(sim_matrix, 0)

    # Apply threshold to reduce noise
    threshold = np.percentile(sim_matrix, 50)
    sim_matrix[sim_matrix < threshold] = 0

    # Build graph and compute PageRank
    graph = nx.from_numpy_array(sim_matrix)
    scores = nx.pagerank(graph, alpha=alpha, max_iter=100)

    # Rank sentences
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    # Get top-N indices and sort by original position
    top_indices = sorted([idx for idx, _ in ranked[:top_n]])

    return [sentences[i] for i in top_indices]


def extract_key_sentences_textrank(
    article_text: str,
    n_sentences: int = 10,
    model_name: str = "all-MiniLM-L6-v2",
) -> str:
    """
    Convenience wrapper: extract key sentences from article text.

    Args:
        article_text: Full article text
        n_sentences: Number of sentences to extract
        model_name: Sentence-transformer model

    Returns:
        Concatenated top-N sentences
    """
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
    from utils import split_sentences

    sentences = split_sentences(article_text)

    if len(sentences) <= n_sentences:
        return article_text

    try:
        top_sentences = textrank_sentences(
            sentences, top_n=n_sentences, model_name=model_name
        )
        return " ".join(top_sentences)
    except Exception as e:
        logger.warning(f"TextRank failed: {e}, falling back to first-N")
        return " ".join(sentences[:n_sentences])


if __name__ == "__main__":
    sample = [
        "Artificial intelligence is transforming healthcare in unprecedented ways.",
        "Machine learning algorithms can now detect diseases earlier than traditional methods.",
        "Deep learning models have shown remarkable accuracy in medical imaging.",
        "Natural language processing helps doctors analyze patient records efficiently.",
        "These advances are leading to better patient outcomes worldwide.",
        "However, ethical concerns about AI in healthcare remain significant.",
        "Privacy issues and algorithmic bias are key challenges.",
        "Researchers are working on making AI more transparent.",
        "The future will involve collaboration between AI and human doctors.",
        "Regulatory frameworks are being developed for safe deployment.",
    ]

    top = textrank_sentences(sample, top_n=3)
    print("TextRank top-3:")
    for s in top:
        print(f"  → {s}")

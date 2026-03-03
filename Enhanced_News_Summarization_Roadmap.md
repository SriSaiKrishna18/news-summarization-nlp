# 🔍 Enhanced News Summarization System
### Hallucination-Audited · Cross-Source · Citation-Grounded · Temporally-Aware
#### A Research-Grade + Production-Ready Enhancement Roadmap

> **Reframed Vision:** Move beyond "another summarizer" to build a **News Intelligence System** — one that summarizes, audits its own faithfulness, detects cross-source conflicts, grounds every claim with citations, and tracks how stories evolve over time.

---

## Table of Contents

1. [Enhanced Architecture Overview](#1-enhanced-architecture-overview)
2. [Enhancement 1 — Hallucination Detection Layer](#2-enhancement-1--hallucination-detection-layer)
3. [Enhancement 2 — Cross-Source Conflict Detection](#3-enhancement-2--cross-source-conflict-detection)
4. [Enhancement 3 — Sentence-Level Citation Grounding](#4-enhancement-3--sentence-level-citation-grounding)
5. [Enhancement 4 — Temporal Story Evolution](#5-enhancement-4--temporal-story-evolution)
6. [Enhancement 5 — Modern Evaluation Suite](#6-enhancement-5--modern-evaluation-suite)
7. [Enhancement 6 — Domain-Specific Fine-Tuning](#7-enhancement-6--domain-specific-fine-tuning)
8. [Enhanced Production App](#8-enhanced-production-app)
9. [Updated Directory Structure](#9-updated-directory-structure)
10. [Updated Timeline](#10-updated-timeline)
11. [Final Deliverables & Success Metrics](#11-final-deliverables--success-metrics)

---

## 1. Enhanced Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        INPUT LAYER                                      │
│   Single Article URL  |  Multi-URL (same event)  |  Paste Text         │
└────────────────────────────────┬────────────────────────────────────────┘
                                 ↓
┌─────────────────────────────────────────────────────────────────────────┐
│                     DATA PIPELINE (Phase 1–2, unchanged)                │
│  Web Scraper → Raw Articles → EDA → Cleaned Dataset → HF Dataset       │
└────────────────────────────────┬────────────────────────────────────────┘
                                 ↓
┌─────────────────────────────────────────────────────────────────────────┐
│              BASE MODEL (Phase 3–4, unchanged)                          │
│         Flan-T5-Large + LoRA → Fine-Tuned Summarizer                   │
└────────────────────────────────┬────────────────────────────────────────┘
                                 ↓
┌─────────────────────────────────────────────────────────────────────────┐
│                    ENHANCEMENT LAYER  ← NEW                             │
│                                                                         │
│  ┌─────────────────┐  ┌──────────────────┐  ┌───────────────────────┐  │
│  │ Enhancement 1   │  │  Enhancement 2   │  │    Enhancement 3      │  │
│  │ Hallucination   │  │  Cross-Source    │  │  Citation Grounding   │  │
│  │ Detection       │  │  Conflict Detect │  │  (Sentence-level)     │  │
│  │ (DeBERTa NLI)   │  │  (BERTopic +     │  │  (Cosine similarity)  │  │
│  │                 │  │   Clustering)    │  │                       │  │
│  └────────┬────────┘  └────────┬─────────┘  └──────────┬────────────┘  │
│           │                   │                        │               │
│  ┌────────▼───────────────────▼────────────────────────▼────────────┐  │
│  │                    Enhancement 4                                  │  │
│  │              Temporal Story Evolution                             │  │
│  │         (Timeline builder across scraped dates)                   │  │
│  └───────────────────────────────────────────────────────────────────┘  │
└────────────────────────────────┬────────────────────────────────────────┘
                                 ↓
┌─────────────────────────────────────────────────────────────────────────┐
│                  EVALUATION LAYER  ← UPGRADED                           │
│  ROUGE + BERTScore + SummaC + QAEval + AlignScore + G-Eval             │
└────────────────────────────────┬────────────────────────────────────────┘
                                 ↓
┌─────────────────────────────────────────────────────────────────────────┐
│                  PRODUCTION APP  ← ENHANCED                             │
│   FastAPI Backend  →  Streamlit UI with audit panels, citation         │
│   highlights, conflict views, and timeline visualization                │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Enhancement 1 — Hallucination Detection Layer

> **Research Angle:** Detecting when a model lies about what it read.
> **Industry Angle:** Every company deploying LLMs needs this.
> **Deliverable:** Per-summary faithfulness audit with sentence-level Supported / Contradicted / Unverified labels.

### 2.1 What It Does

After your T5 model generates a summary, this layer runs each summary sentence through an NLI (Natural Language Inference) model against the source article. Every sentence is classified as:

- ✅ **Supported** — the article directly entails this claim
- ❌ **Contradicted** — the article says the opposite
- ⚠️ **Unverified** — the claim cannot be confirmed from the article (hallucination)

A final **Faithfulness Score (0–1)** is computed for the entire summary.

### 2.2 How It Works — Technical Pipeline

```
Source Article
      │
      ▼
[Split into premise chunks of ~512 tokens]
      │
      ▼
Summary Sentence 1 ──────────────────────────────────────────┐
Summary Sentence 2 ──► DeBERTa NLI (cross-encoder) ──► Labels│
Summary Sentence N ──────────────────────────────────────────┘
      │
      ▼
Aggregate → Faithfulness Score + Per-sentence labels
```

**NLI Scoring Logic:**
```
For each summary sentence s:
    For each article chunk c:
        score = NLI(premise=c, hypothesis=s)
        → returns [ENTAILMENT, NEUTRAL, CONTRADICTION]
    
    Final label for s:
        if max(ENTAILMENT scores) > 0.7  → SUPPORTED
        if max(CONTRADICTION scores) > 0.6 → CONTRADICTED
        else → UNVERIFIED

Faithfulness Score = count(SUPPORTED) / total_sentences
```

### 2.3 Model Choice

| Model | Size | Speed | Accuracy |
|---|---|---|---|
| `cross-encoder/nli-deberta-v3-base` | 184M | Medium | **Best for this task** |
| `cross-encoder/nli-MiniLM2-L6-H768` | 66M | Fast | Good for production |
| `facebook/bart-large-mnli` | 407M | Slow | Overkill |

**Recommendation:** Use `cross-encoder/nli-deberta-v3-base` for evaluation, `nli-MiniLM2` for real-time production inference.

### 2.4 Implementation

**File: `enhancements/hallucination/detector.py`**

```python
from transformers import pipeline
from nltk.tokenize import sent_tokenize
import numpy as np

class HallucinationDetector:
    def __init__(self, model_name="cross-encoder/nli-deberta-v3-base"):
        self.nli = pipeline(
            "text-classification",
            model=model_name,
            device=0  # GPU if available, else -1 for CPU
        )
        self.chunk_size = 400  # tokens per premise chunk
    
    def _chunk_article(self, article_text: str) -> list[str]:
        """Split article into overlapping chunks for NLI comparison."""
        words = article_text.split()
        chunks = []
        step = self.chunk_size // 2  # 50% overlap
        for i in range(0, len(words), step):
            chunk = " ".join(words[i:i + self.chunk_size])
            chunks.append(chunk)
            if i + self.chunk_size >= len(words):
                break
        return chunks

    def _classify_sentence(self, sentence: str, article_chunks: list[str]) -> dict:
        """Run NLI between one summary sentence and all article chunks."""
        best_entailment = 0.0
        best_contradiction = 0.0
        
        for chunk in article_chunks:
            input_text = f"{chunk} [SEP] {sentence}"
            result = self.nli(input_text, truncation=True, max_length=512)
            label = result[0]['label'].upper()
            score = result[0]['score']
            
            if label == "ENTAILMENT":
                best_entailment = max(best_entailment, score)
            elif label == "CONTRADICTION":
                best_contradiction = max(best_contradiction, score)
        
        # Classification logic
        if best_entailment > 0.70:
            verdict = "SUPPORTED"
            confidence = best_entailment
        elif best_contradiction > 0.60:
            verdict = "CONTRADICTED"
            confidence = best_contradiction
        else:
            verdict = "UNVERIFIED"
            confidence = 1.0 - best_entailment
        
        return {
            "verdict": verdict,
            "confidence": round(confidence, 3),
            "entailment_score": round(best_entailment, 3),
            "contradiction_score": round(best_contradiction, 3)
        }

    def audit(self, article_text: str, summary: str) -> dict:
        """
        Full faithfulness audit of a summary against its source article.
        
        Returns:
            {
                "faithfulness_score": 0.87,
                "sentences": [
                    {
                        "text": "The president signed the bill.",
                        "verdict": "SUPPORTED",
                        "confidence": 0.92,
                        "entailment_score": 0.92,
                        "contradiction_score": 0.03
                    },
                    ...
                ],
                "supported_count": 5,
                "contradicted_count": 0,
                "unverified_count": 1
            }
        """
        sentences = sent_tokenize(summary)
        chunks = self._chunk_article(article_text)
        
        results = []
        for sent in sentences:
            if len(sent.split()) < 5:  # Skip very short sentences
                continue
            classification = self._classify_sentence(sent, chunks)
            classification["text"] = sent
            results.append(classification)
        
        supported = sum(1 for r in results if r["verdict"] == "SUPPORTED")
        contradicted = sum(1 for r in results if r["verdict"] == "CONTRADICTED")
        unverified = sum(1 for r in results if r["verdict"] == "UNVERIFIED")
        total = len(results)
        
        faithfulness_score = supported / total if total > 0 else 0.0
        
        return {
            "faithfulness_score": round(faithfulness_score, 3),
            "sentences": results,
            "supported_count": supported,
            "contradicted_count": contradicted,
            "unverified_count": unverified,
            "total_sentences": total
        }
```

**File: `enhancements/hallucination/batch_audit.py`**

```python
import json
import pandas as pd
from tqdm import tqdm
from detector import HallucinationDetector

def batch_audit_dataset(test_data_path: str, output_path: str):
    """
    Run hallucination audit on entire test set.
    Produces a CSV with faithfulness scores for all samples.
    """
    detector = HallucinationDetector()
    df = pd.read_csv(test_data_path)
    
    results = []
    for _, row in tqdm(df.iterrows(), total=len(df)):
        audit = detector.audit(row['article'], row['generated_summary'])
        results.append({
            "id": row.get('id', _),
            "faithfulness_score": audit["faithfulness_score"],
            "supported": audit["supported_count"],
            "contradicted": audit["contradicted_count"],
            "unverified": audit["unverified_count"],
            "full_audit": json.dumps(audit["sentences"])
        })
    
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_path, index=False)
    
    print(f"\n=== Hallucination Audit Summary ===")
    print(f"Mean Faithfulness Score: {results_df['faithfulness_score'].mean():.3f}")
    print(f"% Summaries > 0.8 faithfulness: {(results_df['faithfulness_score'] > 0.8).mean()*100:.1f}%")
    print(f"% Summaries with any contradiction: {(results_df['contradicted'] > 0).mean()*100:.1f}%")

if __name__ == "__main__":
    batch_audit_dataset(
        "data/test_with_summaries.csv",
        "evaluation/results/hallucination_audit.csv"
    )
```

### 2.5 Training Data Enhancement

Use hallucination detection to **filter your training data** — remove samples where the reference summary has low faithfulness to the article. This is called **faithfulness-aware dataset filtering** and directly improves model quality.

```python
def filter_faithful_pairs(dataset, faithfulness_threshold=0.75):
    """Remove training pairs where reference summary has low faithfulness."""
    detector = HallucinationDetector(model_name="cross-encoder/nli-MiniLM2-L6-H768")
    
    faithful_indices = []
    for i, example in enumerate(tqdm(dataset)):
        audit = detector.audit(example['article'], example['highlights'])
        if audit['faithfulness_score'] >= faithfulness_threshold:
            faithful_indices.append(i)
    
    return dataset.select(faithful_indices)

# Apply before training
train_dataset = filter_faithful_pairs(raw_train_dataset, threshold=0.75)
print(f"Retained {len(train_dataset)} / {len(raw_train_dataset)} faithful training pairs")
```

### 2.6 Phase Deliverables

- [ ] `HallucinationDetector` class with full NLI pipeline
- [ ] Batch audit script for entire test set
- [ ] Faithfulness scores per summary (CSV export)
- [ ] Faithfulness-filtered training dataset
- [ ] Faithfulness distribution plot (histogram)
- [ ] Integration with FastAPI (`/audit` endpoint)
- [ ] UI component: color-coded sentence labels (green/red/yellow)

---

## 3. Enhancement 2 — Cross-Source Conflict Detection

> **Research Angle:** Multi-document NLI and event-level fact aggregation.
> **Industry Angle:** Journalists, analysts, and researchers need this.
> **Deliverable:** Unified event summary with explicit conflict flags across sources.

### 3.1 What It Does

Given multiple articles about the **same news event** from different sources:

1. Verify they're about the same event (clustering)
2. Extract key factual claims from each article
3. Compare claims across sources — detect agreements and conflicts
4. Generate a unified summary that explicitly states where sources disagree

**Example output:**
```
📰 UNIFIED SUMMARY — "Turkey Earthquake, Feb 2026"

✅ AGREED: A 7.2 magnitude earthquake struck southeastern Turkey on Feb 14.
✅ AGREED: The earthquake caused widespread building collapses in 3 provinces.
⚔️ CONFLICT: Death toll — Reuters reports 312, BBC reports 289, Al Jazeera reports 340+
⚔️ CONFLICT: International aid — AP says 15 countries responded; CNN reports only 8.
⚠️ UNIQUE (Al Jazeera only): Government's delayed response criticized by opposition.
⚠️ UNIQUE (Reuters only): Aftershock of 5.1 recorded 6 hours later.
```

### 3.2 Technical Pipeline

```
[Article 1 — BBC]    [Article 2 — Reuters]    [Article 3 — AP]
       │                      │                      │
       ▼                      ▼                      ▼
[Claim Extraction] ──────────────────────────────────►
       │              (Structured claims per article)
       ▼
[Cross-Source NLI Comparison]
       │
       ├── Claim pairs with ENTAILMENT → AGREED
       ├── Claim pairs with CONTRADICTION → CONFLICT
       └── Claims with no match in other sources → UNIQUE
       │
       ▼
[T5: Generate Unified Summary using conflict-aware prompt]
       │
       ▼
[Structured Output: Agreed / Conflict / Unique sections]
```

### 3.3 Event Clustering (Same Event Verification)

Before conflict detection, verify all articles are about the same event:

```python
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

class EventClusterer:
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
    
    def are_same_event(self, articles: list[str], threshold=0.75) -> bool:
        """Check if all articles are about the same event."""
        # Use title + first paragraph for embedding
        snippets = [a[:500] for a in articles]
        embeddings = self.model.encode(snippets)
        
        sim_matrix = cosine_similarity(embeddings)
        # Check average pairwise similarity
        upper_triangle = sim_matrix[np.triu_indices(len(articles), k=1)]
        avg_similarity = upper_triangle.mean()
        
        return avg_similarity >= threshold, avg_similarity
    
    def cluster_articles(self, articles: list[dict], threshold=0.75) -> list[list]:
        """
        Group articles into event clusters.
        Each cluster = all articles about the same event.
        """
        texts = [a['title'] + " " + a['text'][:300] for a in articles]
        embeddings = self.model.encode(texts)
        sim_matrix = cosine_similarity(embeddings)
        
        # Simple greedy clustering
        clusters = []
        assigned = set()
        
        for i in range(len(articles)):
            if i in assigned:
                continue
            cluster = [i]
            assigned.add(i)
            for j in range(i+1, len(articles)):
                if j not in assigned and sim_matrix[i][j] >= threshold:
                    cluster.append(j)
                    assigned.add(j)
            clusters.append([articles[idx] for idx in cluster])
        
        return clusters
```

### 3.4 Claim Extraction

```python
import spacy
import re

class ClaimExtractor:
    """
    Extract atomic factual claims from news articles.
    Each claim is a short, verifiable statement.
    """
    def __init__(self):
        self.nlp = spacy.load("en_core_web_trf")  # Transformer-based for accuracy
    
    def extract_claims(self, article_text: str) -> list[str]:
        doc = self.nlp(article_text)
        claims = []
        
        for sent in doc.sents:
            sent_text = sent.text.strip()
            
            # Skip very short or question sentences
            if len(sent_text.split()) < 8 or sent_text.endswith("?"):
                continue
            
            # Prioritize sentences with named entities and numbers
            has_entity = any(ent.label_ in ['PERSON', 'ORG', 'GPE', 'DATE', 'CARDINAL']
                           for ent in sent.ents)
            has_number = bool(re.search(r'\b\d+\b', sent_text))
            
            if has_entity or has_number:
                claims.append(sent_text)
        
        return claims[:20]  # Top 20 claims per article
```

### 3.5 Cross-Source Conflict Detector

```python
from transformers import pipeline
from itertools import combinations

class ConflictDetector:
    def __init__(self):
        self.nli = pipeline(
            "text-classification",
            model="cross-encoder/nli-deberta-v3-base"
        )
        self.extractor = ClaimExtractor()
    
    def _compare_claims(self, claim_a: str, claim_b: str) -> str:
        """Compare two claims using NLI."""
        result_ab = self.nli(f"{claim_a} [SEP] {claim_b}", truncation=True)
        result_ba = self.nli(f"{claim_b} [SEP] {claim_a}", truncation=True)
        
        label_ab = result_ab[0]['label'].upper()
        label_ba = result_ba[0]['label'].upper()
        
        if label_ab == "CONTRADICTION" or label_ba == "CONTRADICTION":
            return "CONFLICT"
        elif label_ab == "ENTAILMENT" or label_ba == "ENTAILMENT":
            return "AGREE"
        else:
            return "UNRELATED"
    
    def detect_conflicts(self, articles: list[dict]) -> dict:
        """
        Full cross-source conflict analysis.
        
        Args:
            articles: list of {"source": "BBC", "text": "...", "title": "..."}
        
        Returns:
            Structured conflict report
        """
        # Extract claims per article
        article_claims = {}
        for article in articles:
            claims = self.extractor.extract_claims(article['text'])
            article_claims[article['source']] = claims
        
        agreed = []
        conflicts = []
        unique = []
        
        sources = list(article_claims.keys())
        
        # Compare all claim pairs across sources
        for source_a, source_b in combinations(sources, 2):
            for claim_a in article_claims[source_a]:
                for claim_b in article_claims[source_b]:
                    relation = self._compare_claims(claim_a, claim_b)
                    
                    if relation == "AGREE":
                        agreed.append({
                            "claim": claim_a,
                            "sources": [source_a, source_b]
                        })
                    elif relation == "CONFLICT":
                        conflicts.append({
                            f"{source_a}_claim": claim_a,
                            f"{source_b}_claim": claim_b,
                            "sources": [source_a, source_b]
                        })
        
        # Find unique claims (not matched in any other source)
        for source, claims in article_claims.items():
            other_sources = [s for s in sources if s != source]
            for claim in claims:
                is_unique = True
                for other_source in other_sources:
                    for other_claim in article_claims[other_source]:
                        if self._compare_claims(claim, other_claim) in ["AGREE", "CONFLICT"]:
                            is_unique = False
                            break
                if is_unique:
                    unique.append({"claim": claim, "source": source})
        
        return {
            "sources_analyzed": sources,
            "agreed_facts": self._deduplicate(agreed),
            "conflicts": conflicts,
            "unique_claims": unique,
            "conflict_score": len(conflicts) / max(len(agreed) + len(conflicts), 1)
        }
    
    def _deduplicate(self, items: list) -> list:
        """Simple deduplication by claim text."""
        seen = set()
        result = []
        for item in items:
            key = item.get('claim', '')[:100]
            if key not in seen:
                seen.add(key)
                result.append(item)
        return result
```

### 3.6 Unified Summary Generation

```python
def generate_unified_summary(conflict_report: dict, model, tokenizer) -> str:
    """
    Use T5 to generate a unified summary from conflict-aware structured input.
    """
    # Build conflict-aware prompt
    agreed_text = ". ".join([f['claim'] for f in conflict_report['agreed_facts'][:5]])
    conflict_text = ". ".join([
        f"[CONFLICT] {list(c.values())[0]} vs {list(c.values())[1]}"
        for c in conflict_report['conflicts'][:5]
    ])
    unique_text = ". ".join([
        f"[{u['source']} only] {u['claim']}"
        for u in conflict_report['unique_claims'][:5]
    ])
    
    prompt = f"""summarize multi-source news with conflicts:
AGREED FACTS: {agreed_text}
CONFLICTING REPORTS: {conflict_text}
UNIQUE CLAIMS: {unique_text}
Generate a unified summary noting disagreements:"""
    
    inputs = tokenizer(prompt, return_tensors='pt', max_length=1024, truncation=True)
    outputs = model.generate(
        **inputs,
        max_length=200,
        num_beams=4,
        no_repeat_ngram_size=3
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)
```

### 3.7 Phase Deliverables

- [ ] `EventClusterer` — groups articles by same event
- [ ] `ClaimExtractor` — extracts atomic factual claims per article
- [ ] `ConflictDetector` — cross-source NLI comparison
- [ ] Unified summary generation with conflict-aware T5 prompt
- [ ] `/multi-summarize` API endpoint (accepts list of URLs)
- [ ] UI panel: side-by-side source view with conflict highlights
- [ ] Conflict score metric in evaluation report

---

## 4. Enhancement 3 — Sentence-Level Citation Grounding

> **Research Angle:** Explainability and attribution in abstractive summarization.
> **Industry Angle:** Journalists and legal analysts need auditable outputs.
> **Deliverable:** Every summary sentence is linked back to its source sentence(s) in the original article.

### 4.1 What It Does

Transforms an opaque black-box summary into a **fully auditable, cited output:**

```
Summary sentence:                         Source sentence in article:
─────────────────────────────────────     ──────────────────────────────────────
"The government announced a $2B relief   ← "Officials at the Ministry of Finance
 package for earthquake victims."           declared a two-billion dollar emergency
                                            assistance fund for those displaced..."
                                            [Match score: 0.91]

"Rescue teams from 12 countries           ← "International rescue brigades from
 participated in operations."               twelve nations joined local emergency
                                            responders on the ground."
                                            [Match score: 0.88]
```

### 4.2 Technical Pipeline

```
Article Sentences ──► Sentence Transformer ──► Embeddings Matrix (N×768)
                                                         │
Summary Sentences ──► Sentence Transformer ──► Embeddings Matrix (M×768)
                                                         │
                                              Cosine Similarity (M×N)
                                                         │
                                              Top-K matches per summary sentence
                                                         │
                                              Citation Assignment
```

### 4.3 Implementation

**File: `enhancements/citation/grounder.py`**

```python
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.tokenize import sent_tokenize
import numpy as np

class CitationGrounder:
    """
    Links each summary sentence to its source sentence(s)
    in the original article using semantic similarity.
    """
    def __init__(self, model_name='all-mpnet-base-v2', top_k=2):
        # all-mpnet-base-v2 is stronger than MiniLM for precise matching
        self.model = SentenceTransformer(model_name)
        self.top_k = top_k
        self.support_threshold = 0.55  # Minimum similarity to cite
    
    def ground(self, article_text: str, summary: str) -> dict:
        """
        Ground every summary sentence to source sentences.
        
        Returns:
            {
                "grounded_sentences": [
                    {
                        "summary_sentence": "...",
                        "citations": [
                            {
                                "source_sentence": "...",
                                "source_sentence_index": 4,
                                "similarity_score": 0.91,
                                "char_start": 230,
                                "char_end": 410
                            }
                        ],
                        "grounding_score": 0.91,
                        "is_grounded": True
                    }
                ],
                "overall_grounding_score": 0.87,
                "ungrounded_sentences": [...],
                "coverage_score": 0.73  # % of article sentences cited at least once
            }
        """
        article_sentences = sent_tokenize(article_text)
        summary_sentences = sent_tokenize(summary)
        
        # Filter very short sentences
        article_sentences = [s for s in article_sentences if len(s.split()) > 5]
        summary_sentences = [s for s in summary_sentences if len(s.split()) > 5]
        
        # Encode all sentences
        article_embeddings = self.model.encode(article_sentences, 
                                                convert_to_numpy=True,
                                                show_progress_bar=False)
        summary_embeddings = self.model.encode(summary_sentences,
                                                convert_to_numpy=True,
                                                show_progress_bar=False)
        
        # Compute similarity matrix (summary_sentences × article_sentences)
        sim_matrix = cosine_similarity(summary_embeddings, article_embeddings)
        
        grounded_sentences = []
        cited_article_indices = set()
        
        for i, (summ_sent, sim_scores) in enumerate(zip(summary_sentences, sim_matrix)):
            # Get top-K article sentences
            top_k_indices = np.argsort(sim_scores)[::-1][:self.top_k]
            
            citations = []
            for idx in top_k_indices:
                score = float(sim_scores[idx])
                if score >= self.support_threshold:
                    art_sent = article_sentences[idx]
                    # Find character position in original article
                    char_start = article_text.find(art_sent[:50])
                    
                    citations.append({
                        "source_sentence": art_sent,
                        "source_sentence_index": int(idx),
                        "similarity_score": round(score, 3),
                        "char_start": char_start,
                        "char_end": char_start + len(art_sent) if char_start >= 0 else -1
                    })
                    cited_article_indices.add(idx)
            
            grounding_score = float(sim_scores[top_k_indices[0]]) if citations else 0.0
            
            grounded_sentences.append({
                "summary_sentence": summ_sent,
                "sentence_index": i,
                "citations": citations,
                "grounding_score": round(grounding_score, 3),
                "is_grounded": grounding_score >= self.support_threshold
            })
        
        grounded_count = sum(1 for s in grounded_sentences if s["is_grounded"])
        overall_score = grounded_count / len(grounded_sentences) if grounded_sentences else 0
        coverage = len(cited_article_indices) / len(article_sentences) if article_sentences else 0
        
        ungrounded = [s["summary_sentence"] for s in grounded_sentences if not s["is_grounded"]]
        
        return {
            "grounded_sentences": grounded_sentences,
            "overall_grounding_score": round(overall_score, 3),
            "ungrounded_sentences": ungrounded,
            "coverage_score": round(coverage, 3),
            "total_summary_sentences": len(summary_sentences),
            "total_article_sentences": len(article_sentences)
        }
    
    def get_highlighted_article(self, article_text: str, grounding_result: dict) -> list[dict]:
        """
        Returns article text with citation highlights for UI rendering.
        Each span has: text, is_cited, cited_by (summary sentence index)
        """
        article_sentences = sent_tokenize(article_text)
        cited_map = {}
        
        for gs in grounding_result["grounded_sentences"]:
            for citation in gs["citations"]:
                idx = citation["source_sentence_index"]
                if idx not in cited_map:
                    cited_map[idx] = []
                cited_map[idx].append(gs["sentence_index"])
        
        highlighted = []
        for i, sent in enumerate(article_sentences):
            highlighted.append({
                "text": sent,
                "is_cited": i in cited_map,
                "cited_by_summary_sentences": cited_map.get(i, []),
                "sentence_index": i
            })
        
        return highlighted
```

### 4.4 Citation Quality Metrics

```python
def evaluate_citation_quality(test_data: list) -> dict:
    """
    Evaluate citation grounding across test set.
    Reports: grounding rate, coverage, avg similarity scores.
    """
    grounder = CitationGrounder()
    results = []
    
    for sample in test_data:
        result = grounder.ground(sample['article'], sample['generated_summary'])
        results.append(result)
    
    return {
        "mean_grounding_score": np.mean([r['overall_grounding_score'] for r in results]),
        "mean_coverage_score": np.mean([r['coverage_score'] for r in results]),
        "pct_fully_grounded": np.mean([r['overall_grounding_score'] == 1.0 for r in results]) * 100,
        "pct_any_ungrounded": np.mean([len(r['ungrounded_sentences']) > 0 for r in results]) * 100
    }
```

### 4.5 Phase Deliverables

- [ ] `CitationGrounder` class with cosine similarity matching
- [ ] Article highlighting output for UI (cited spans marked)
- [ ] Citation quality metrics on test set
- [ ] `/ground` API endpoint
- [ ] UI: split-screen view — summary with numbered citations, article with highlighted source spans
- [ ] Citation coverage score added to evaluation report

---

## 5. Enhancement 4 — Temporal Story Evolution

> **Research Angle:** Timeline-aware multi-document summarization.
> **Industry Angle:** Track how narratives change — critical for journalism and intelligence.
> **Deliverable:** Automatic story timeline showing how facts, tone, and narrative evolved across dates.

### 5.1 What It Does

Scrapes multiple articles on the same topic across different dates and builds a **temporal narrative:**

```
📅 STORY TIMELINE: "Climate Bill — US Congress"

Feb 01 ─── "Senate introduces $500B climate bill with bipartisan support"
              Key facts: $500B, bipartisan, introduced
              Tone: Optimistic

Feb 08 ─── "Climate bill faces opposition from oil-state senators"
              Changed: Opposition emerged, bipartisan framing weakened
              Tone: Uncertain

Feb 15 ─── "Climate bill passes Senate 54-46 after last-minute amendments"
              Changed: Passed (major development), cost revised to $420B
              Key fact change: $500B → $420B
              Tone: Mixed

Feb 22 ─── "President signs climate bill into law, largest in US history"
              Changed: Enacted (final state)
              Tone: Positive / Historic
```

### 5.2 Technical Pipeline

```
[Scraped Articles with Dates] ──► Sort by publish_date
                                        │
                              ──► Event Clustering (same topic)
                                        │
                        ┌──────────────┴──────────────┐
                        ▼                             ▼
              [T5 Summary per date]        [Fact Extraction per date]
                        │                             │
                        └──────────────┬──────────────┘
                                       ▼
                          [Change Detection between
                           consecutive time points]
                                       │
                                       ▼
                          [Timeline Builder → JSON]
                                       │
                                       ▼
                          [UI: Interactive timeline]
```

### 5.3 Implementation

**File: `enhancements/temporal/timeline_builder.py`**

```python
from datetime import datetime
import spacy
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

class TimelineBuilder:
    """
    Builds a temporal narrative timeline from date-sorted articles.
    """
    def __init__(self):
        self.nlp = spacy.load("en_core_web_trf")
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
    
    def _extract_key_facts(self, text: str) -> dict:
        """Extract numbers, entities, and key claims from text."""
        doc = self.nlp(text[:1000])
        
        entities = {
            "people": [ent.text for ent in doc.ents if ent.label_ == "PERSON"],
            "organizations": [ent.text for ent in doc.ents if ent.label_ == "ORG"],
            "locations": [ent.text for ent in doc.ents if ent.label_ == "GPE"],
            "numbers": [ent.text for ent in doc.ents if ent.label_ in ["CARDINAL", "MONEY", "PERCENT"]],
            "dates": [ent.text for ent in doc.ents if ent.label_ == "DATE"]
        }
        return entities
    
    def _detect_changes(self, facts_a: dict, facts_b: dict, 
                        summary_a: str, summary_b: str) -> dict:
        """Detect what changed between two time points."""
        changes = {}
        
        # Numerical changes (most important in news)
        nums_a = set(facts_a.get("numbers", []))
        nums_b = set(facts_b.get("numbers", []))
        new_numbers = nums_b - nums_a
        removed_numbers = nums_a - nums_b
        
        if new_numbers or removed_numbers:
            changes["numerical_changes"] = {
                "new": list(new_numbers),
                "removed": list(removed_numbers)
            }
        
        # New entities
        for entity_type in ["people", "organizations", "locations"]:
            set_a = set(facts_a.get(entity_type, []))
            set_b = set(facts_b.get(entity_type, []))
            new_entities = set_b - set_a
            if new_entities:
                changes[f"new_{entity_type}"] = list(new_entities)
        
        # Semantic drift
        emb_a = self.embedder.encode([summary_a])
        emb_b = self.embedder.encode([summary_b])
        semantic_similarity = float(cosine_similarity(emb_a, emb_b)[0][0])
        changes["semantic_drift"] = round(1.0 - semantic_similarity, 3)
        changes["narrative_shifted"] = semantic_similarity < 0.70
        
        return changes
    
    def build_timeline(self, articles: list[dict], summarizer_fn) -> dict:
        """
        Build a full temporal timeline.
        
        Args:
            articles: list of {"text": "...", "title": "...", 
                               "source": "BBC", "publish_date": "2026-02-01"}
            summarizer_fn: callable that takes article text → summary string
        
        Returns:
            Timeline dict with events, changes, and overall narrative arc
        """
        # Sort by date
        articles_sorted = sorted(
            articles,
            key=lambda x: datetime.strptime(x['publish_date'], '%Y-%m-%d')
        )
        
        timeline_events = []
        previous_summary = None
        previous_facts = None
        
        for i, article in enumerate(articles_sorted):
            summary = summarizer_fn(article['text'])
            facts = self._extract_key_facts(article['text'])
            
            event = {
                "date": article['publish_date'],
                "source": article['source'],
                "title": article['title'],
                "summary": summary,
                "key_facts": facts,
                "event_index": i
            }
            
            # Detect changes from previous time point
            if previous_summary and previous_facts:
                changes = self._detect_changes(
                    previous_facts, facts,
                    previous_summary, summary
                )
                event["changes_from_previous"] = changes
                event["is_major_development"] = (
                    changes.get("semantic_drift", 0) > 0.3 or
                    bool(changes.get("numerical_changes")) or
                    changes.get("narrative_shifted", False)
                )
            else:
                event["changes_from_previous"] = {}
                event["is_major_development"] = True  # First event is always major
            
            timeline_events.append(event)
            previous_summary = summary
            previous_facts = facts
        
        # Build narrative arc summary
        first_summary = timeline_events[0]['summary']
        last_summary = timeline_events[-1]['summary']
        major_events = [e for e in timeline_events if e.get('is_major_development')]
        
        return {
            "topic": articles_sorted[0]['title'],
            "date_range": {
                "start": articles_sorted[0]['publish_date'],
                "end": articles_sorted[-1]['publish_date']
            },
            "total_articles": len(articles),
            "major_developments": len(major_events),
            "timeline": timeline_events,
            "opening_narrative": first_summary,
            "closing_narrative": last_summary,
            "overall_semantic_drift": round(
                1.0 - float(cosine_similarity(
                    self.embedder.encode([first_summary]),
                    self.embedder.encode([last_summary])
                )[0][0]), 3
            )
        }
```

### 5.4 Temporal Scraping Strategy

Modify your scraper to collect articles over time on the same topics:

```python
# scraping/temporal_scraper.py

class TemporalScraper:
    """
    Scrapes articles on specified topics across a date range.
    Builds a corpus for timeline analysis.
    """
    TOPIC_QUERIES = {
        "climate_bill": ["climate bill", "climate legislation", "green energy act"],
        "ukraine_war": ["ukraine russia", "ukraine conflict", "zelensky"],
        # Add your topics
    }
    
    def scrape_topic_over_time(self, topic: str, start_date: str, end_date: str,
                                sources: list[str]) -> list[dict]:
        """
        Collect all articles on a topic between two dates.
        Uses RSS feed date filtering + keyword matching.
        """
        articles = []
        queries = self.TOPIC_QUERIES.get(topic, [topic])
        
        for source in sources:
            feed = self._fetch_rss(source)
            for entry in feed.entries:
                pub_date = self._parse_date(entry.get('published', ''))
                if not (start_date <= pub_date <= end_date):
                    continue
                if any(q.lower() in entry.title.lower() for q in queries):
                    article = self._parse_article(entry.link)
                    if article:
                        article['publish_date'] = pub_date
                        articles.append(article)
        
        return sorted(articles, key=lambda x: x['publish_date'])
```

### 5.5 Phase Deliverables

- [ ] `TimelineBuilder` class with change detection
- [ ] `TemporalScraper` for topic-based time-range collection
- [ ] JSON timeline output format
- [ ] `/timeline` API endpoint
- [ ] UI: interactive timeline visualization (chronological cards with change badges)
- [ ] Semantic drift metric added to evaluation report

---

## 6. Enhancement 5 — Modern Evaluation Suite

> **Why This Matters:** ROUGE alone is discredited. A modern eval suite signals you understand the field.
> **Deliverable:** Comprehensive evaluation report with 6 metrics and baseline comparisons.

### 6.1 Complete Metrics Stack

| Metric | What It Measures | Why It Matters |
|---|---|---|
| **ROUGE-1/2/L** | N-gram overlap | Compatibility with prior work |
| **BERTScore** | Semantic similarity (contextual) | Captures paraphrase quality |
| **SummaC** | NLI-based faithfulness | Factual consistency |
| **QAEval** | QA-based factual accuracy | Information completeness |
| **AlignScore** | Information alignment | Comprehensive faithfulness |
| **G-Eval** | GPT-4 as judge (human-aligned) | Most human-correlated |

### 6.2 Full Evaluation Implementation

**File: `evaluation/modern_eval.py`**

```python
import json
import numpy as np
import pandas as pd
from rouge_score import rouge_scorer
from bert_score import score as bert_score_fn
from transformers import pipeline
from tqdm import tqdm

class ModernEvaluator:
    """
    Comprehensive modern evaluation suite for summarization.
    Computes ROUGE, BERTScore, SummaC, and optionally G-Eval.
    """
    def __init__(self, use_gpu=True):
        self.device = 0 if use_gpu else -1
        self.rouge = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL'], use_stemmer=True
        )
        self.nli = pipeline(
            "text-classification",
            model="cross-encoder/nli-deberta-v3-base",
            device=self.device
        )
    
    # ── ROUGE ──────────────────────────────────────────────────────────────
    def compute_rouge(self, predictions: list[str], references: list[str]) -> dict:
        scores = [self.rouge.score(ref, pred) 
                  for pred, ref in zip(predictions, references)]
        return {
            "rouge1": np.mean([s['rouge1'].fmeasure for s in scores]),
            "rouge2": np.mean([s['rouge2'].fmeasure for s in scores]),
            "rougeL": np.mean([s['rougeL'].fmeasure for s in scores]),
        }
    
    # ── BERTScore ─────────────────────────────────────────────────────────
    def compute_bertscore(self, predictions: list[str], references: list[str]) -> dict:
        P, R, F1 = bert_score_fn(predictions, references, lang='en',
                                   model_type='microsoft/deberta-xlarge-mnli',
                                   verbose=False)
        return {
            "bertscore_precision": P.mean().item(),
            "bertscore_recall": R.mean().item(),
            "bertscore_f1": F1.mean().item()
        }
    
    # ── SummaC (NLI-based faithfulness) ───────────────────────────────────
    def compute_summac(self, articles: list[str], predictions: list[str]) -> dict:
        """SummaC-style: NLI between article sentences and summary sentences."""
        from nltk.tokenize import sent_tokenize
        
        scores = []
        for article, summary in tqdm(zip(articles, predictions), desc="SummaC"):
            art_sents = sent_tokenize(article)[:20]
            sum_sents = sent_tokenize(summary)
            
            sent_scores = []
            for sum_sent in sum_sents:
                best = 0.0
                for art_sent in art_sents:
                    result = self.nli(
                        f"{art_sent[:256]} [SEP] {sum_sent}",
                        truncation=True
                    )
                    if result[0]['label'].upper() == 'ENTAILMENT':
                        best = max(best, result[0]['score'])
                sent_scores.append(best)
            
            scores.append(np.mean(sent_scores) if sent_scores else 0.0)
        
        return {"summac_score": np.mean(scores)}
    
    # ── Novel N-gram Ratio ────────────────────────────────────────────────
    def compute_novelty(self, articles: list[str], predictions: list[str],
                         n: int = 2) -> dict:
        from nltk.util import ngrams
        
        ratios = []
        for article, summary in zip(articles, predictions):
            art_ngrams = set(ngrams(article.lower().split(), n))
            sum_ngrams = set(ngrams(summary.lower().split(), n))
            if not sum_ngrams:
                continue
            novel = sum_ngrams - art_ngrams
            ratios.append(len(novel) / len(sum_ngrams))
        
        return {f"novel_{n}gram_ratio": np.mean(ratios)}
    
    # ── G-Eval (GPT-4 as judge) ───────────────────────────────────────────
    def compute_geval(self, articles: list[str], predictions: list[str],
                       api_key: str = None, sample_size: int = 100) -> dict:
        """
        G-Eval: Use Claude/GPT-4 to score summaries on 4 dimensions.
        Only runs on a sample (expensive API calls).
        """
        import anthropic
        
        if not api_key:
            return {"geval_skipped": True}
        
        client = anthropic.Anthropic(api_key=api_key)
        sample_indices = np.random.choice(len(articles), 
                                           min(sample_size, len(articles)), 
                                           replace=False)
        
        dimension_scores = {
            "coherence": [], "relevance": [],
            "conciseness": [], "faithfulness": []
        }
        
        for idx in tqdm(sample_indices, desc="G-Eval"):
            prompt = f"""Rate this news summary on 4 dimensions (1-5 integer score each).

Article: {articles[idx][:800]}

Summary: {predictions[idx]}

Return ONLY a JSON object:
{{"coherence": X, "relevance": X, "conciseness": X, "faithfulness": X}}
Where X is an integer 1-5. No other text."""
            
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=100,
                messages=[{"role": "user", "content": prompt}]
            )
            
            try:
                scores = json.loads(response.content[0].text)
                for dim in dimension_scores:
                    if dim in scores:
                        dimension_scores[dim].append(scores[dim])
            except:
                continue
        
        return {f"geval_{dim}": np.mean(scores) 
                for dim, scores in dimension_scores.items() 
                if scores}
    
    # ── Full Evaluation Run ────────────────────────────────────────────────
    def evaluate_all(self, articles: list[str], predictions: list[str],
                      references: list[str], output_path: str = None) -> dict:
        """Run complete evaluation suite."""
        print("Computing ROUGE...")
        rouge = self.compute_rouge(predictions, references)
        
        print("Computing BERTScore...")
        bertscore = self.compute_bertscore(predictions, references)
        
        print("Computing SummaC...")
        summac = self.compute_summac(articles, predictions)
        
        print("Computing Novelty...")
        novelty = self.compute_novelty(articles, predictions)
        
        results = {**rouge, **bertscore, **summac, **novelty}
        
        print("\n" + "="*50)
        print("EVALUATION RESULTS")
        print("="*50)
        for metric, score in results.items():
            print(f"  {metric:30s}: {score:.4f}")
        
        if output_path:
            with open(output_path, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\nResults saved to {output_path}")
        
        return results
```

### 6.3 Baseline Comparison Table

Run evaluation on all systems and produce this table:

| System | ROUGE-2 | BERTScore F1 | SummaC | Novel-2gram | G-Eval Faithfulness |
|---|---|---|---|---|---|
| Lead-3 (extractive baseline) | — | — | — | — | — |
| TextRank only | — | — | — | — | — |
| T5-base zero-shot | — | — | — | — | — |
| T5-base fine-tuned | — | — | — | — | — |
| Flan-T5-large + LoRA | — | — | — | — | — |
| **Hybrid + Faithfulness Filter** | **Target** | **Target** | **Target** | **Target** | **Target** |

*Fill in during experimentation. This table is your research contribution.*

### 6.4 Phase Deliverables

- [ ] `ModernEvaluator` class with all 6 metrics
- [ ] Baseline comparison table (all systems)
- [ ] Evaluation results JSON/CSV export
- [ ] Metrics visualization (radar chart comparing systems)
- [ ] G-Eval human-correlation analysis
- [ ] Updated evaluation report

---

## 7. Enhancement 6 — Domain-Specific Fine-Tuning

> **Goal:** One specialized vertical where your model genuinely outperforms generic LLMs.
> **Recommended Domain: Financial News** (numbers, precision, no hallucination tolerance)

### 7.1 Why Financial News

- Generic LLMs hallucinate numbers (biggest failure mode in finance)
- Earnings reports, market summaries have standard structure (easier to learn)
- High professional value — analysts pay for accurate, fast summaries
- Measurable: a wrong number is objectively wrong

### 7.2 Domain-Specific Data Collection

**Target Sources:**
- Reuters Business / Markets
- Bloomberg (public articles)
- SEC EDGAR press releases (free, structured)
- Yahoo Finance news
- Seeking Alpha (public articles)

**Key Fields:**
```python
{
    "article": "...",
    "summary": "...",
    "domain": "financial",
    "subdomain": "earnings | market_summary | macro | M&A",
    "contains_numbers": True,
    "key_numbers": ["$2.3B revenue", "EPS $1.42", "+12% YoY"]  # extracted
}
```

### 7.3 Number-Preservation Training

Standard summarization models drop or alter numbers. Fix this with a custom loss:

```python
import re
import torch

def extract_numbers(text: str) -> set:
    """Extract all numerical values from text."""
    patterns = [
        r'\$[\d,]+(?:\.\d+)?[BMK]?',  # Dollar amounts
        r'\d+(?:\.\d+)?%',              # Percentages
        r'[\d,]+(?:\.\d+)?(?:\s+(?:billion|million|thousand))?',  # Large numbers
    ]
    numbers = set()
    for pattern in patterns:
        numbers.update(re.findall(pattern, text, re.IGNORECASE))
    return numbers

class NumberPreservationLoss(torch.nn.Module):
    """
    Custom loss that penalizes dropping important numbers from source article.
    Added on top of standard cross-entropy loss.
    """
    def __init__(self, penalty_weight=0.3):
        super().__init__()
        self.penalty_weight = penalty_weight
    
    def forward(self, article_texts: list[str], 
                 generated_texts: list[str]) -> torch.Tensor:
        penalties = []
        for article, generated in zip(article_texts, generated_texts):
            article_numbers = extract_numbers(article)
            generated_numbers = extract_numbers(generated)
            
            if not article_numbers:
                penalties.append(0.0)
                continue
            
            # Penalty: fraction of article numbers missing in generated text
            missing = article_numbers - generated_numbers
            penalty = len(missing) / len(article_numbers)
            penalties.append(penalty)
        
        return torch.tensor(penalties).mean() * self.penalty_weight
```

### 7.4 Domain Adapter Strategy

Train separate LoRA adapters per domain, use a router to select:

```
Input Article
      │
      ▼
[Domain Classifier] → "financial" / "politics" / "sports" / "general"
      │
      ├── financial → Flan-T5 + Financial LoRA adapter
      ├── politics  → Flan-T5 + Politics LoRA adapter
      └── general   → Flan-T5 + General LoRA adapter
      │
      ▼
Domain-Optimized Summary
```

```python
from peft import PeftModel

class DomainAdaptiveSummarizer:
    def __init__(self, base_model_path: str, adapter_paths: dict):
        self.base_model = load_base_model(base_model_path)
        self.adapters = adapter_paths  # {"financial": path, "general": path}
        self.domain_classifier = pipeline(
            "text-classification",
            model="your-domain-classifier"
        )
    
    def predict_domain(self, text: str) -> str:
        result = self.domain_classifier(text[:512])
        return result[0]['label']
    
    def summarize(self, article_text: str) -> dict:
        domain = self.predict_domain(article_text)
        adapter_path = self.adapters.get(domain, self.adapters['general'])
        
        model = PeftModel.from_pretrained(self.base_model, adapter_path)
        summary = generate_summary(model, article_text)
        
        return {"summary": summary, "domain": domain, "adapter_used": adapter_path}
```

### 7.5 Phase Deliverables

- [ ] Financial news scraping pipeline (SEC EDGAR + Reuters)
- [ ] Domain classifier (fine-tuned on 7 categories)
- [ ] Number-preservation loss implementation
- [ ] Domain-specific LoRA adapter for financial news
- [ ] Per-domain ROUGE/BERTScore comparison
- [ ] Number hallucination rate metric (% of generated numbers not in source)

---

## 8. Enhanced Production App

### 8.1 Updated FastAPI Endpoints

```python
# All endpoints for the enhanced system

POST /summarize              # Single article → summary + faithfulness audit
POST /multi-summarize        # Multiple articles (same event) → conflict report + unified summary  
POST /ground                 # Article + summary → citation grounding
POST /timeline               # Articles with dates → temporal timeline
POST /evaluate               # Article + summary → all metrics

GET  /health                 # System health check
GET  /domains                # Available domain adapters
```

### 8.2 Enhanced Streamlit UI Layout

```
┌────────────────────────────────────────────────────────────────────┐
│  📰 News Intelligence System                    [Settings ⚙️]      │
├─────────────────┬──────────────────────────────────────────────────┤
│   INPUT         │   MODE                                           │
│                 │   ○ Single Article                               │
│  [Text Area]    │   ○ Multi-Source (same event)                    │
│  [URL input]    │   ○ Timeline Analysis                            │
│  [Upload .txt]  │                                                  │
│                 │   Domain: [Auto | Financial | Politics | Sports] │
│                 │   Length: [Short | Medium | Long]                │
│                 │                                [Analyze →]       │
├─────────────────┴──────────────────────────────────────────────────┤
│  RESULTS TABS                                                       │
│  [Summary] [Faithfulness Audit] [Citations] [Conflicts] [Timeline] │
├────────────────────────────────────────────────────────────────────┤
│  TAB: Summary                                                       │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │ Generated summary text here...                                │  │
│  └──────────────────────────────────────────────────────────────┘  │
│  Compression: 82% | Words: 542 → 97 | Domain: Financial            │
│                                                                     │
│  TAB: Faithfulness Audit                                            │
│  Faithfulness Score: 0.87 ████████░░ 87%                           │
│  ✅ "Revenue grew 12% to $2.3B" ── SUPPORTED (0.94)               │
│  ⚠️  "CEO announced retirement" ── UNVERIFIED (0.41)               │
│  ❌ "Stock rose 5%" ── CONTRADICTED (0.81) [article says fell 3%] │
│                                                                     │
│  TAB: Citations                                                     │
│  [Split view: Summary sentences ←→ Highlighted article source]     │
│                                                                     │
│  TAB: Conflicts (multi-source mode)                                 │
│  ✅ AGREED (3): ...  |  ⚔️ CONFLICTS (2): ...  |  ⚠️ UNIQUE (4): ...│
│                                                                     │
│  TAB: Timeline                                                      │
│  [Interactive date slider with narrative evolution cards]           │
└────────────────────────────────────────────────────────────────────┘
```

### 8.3 Enhanced API Response Schema

```python
# schemas.py

class FaithfulnessSentence(BaseModel):
    text: str
    verdict: Literal["SUPPORTED", "CONTRADICTED", "UNVERIFIED"]
    confidence: float
    entailment_score: float
    contradiction_score: float

class CitationLink(BaseModel):
    summary_sentence: str
    source_sentences: list[str]
    similarity_scores: list[float]
    is_grounded: bool

class ConflictReport(BaseModel):
    sources_analyzed: list[str]
    agreed_facts: list[dict]
    conflicts: list[dict]
    unique_claims: list[dict]
    conflict_score: float

class TimelineEvent(BaseModel):
    date: str
    source: str
    summary: str
    is_major_development: bool
    changes_from_previous: dict

class EnhancedSummaryResponse(BaseModel):
    # Core
    summary: str
    domain: str
    compression_ratio: float
    word_count_original: int
    word_count_summary: int
    
    # Enhancement 1
    faithfulness_score: float
    faithfulness_audit: list[FaithfulnessSentence]
    
    # Enhancement 3
    citation_grounding: list[CitationLink]
    overall_grounding_score: float
    
    # Enhancement 2 (multi-source only)
    conflict_report: Optional[ConflictReport] = None
    unified_summary: Optional[str] = None
    
    # Enhancement 4 (timeline mode only)
    timeline: Optional[list[TimelineEvent]] = None
    
    # Metrics
    metrics: Optional[dict] = None
    
    # Meta
    processing_time_seconds: float
    model_used: str
    adapter_used: str
```

---

## 9. Updated Directory Structure

```
news-summarization/
│
├── data/ ...                          # Unchanged from base
│
├── scraping/
│   ├── pipeline.py                    # Base scraper (unchanged)
│   ├── temporal_scraper.py            # ← NEW: topic + date range scraper
│   └── ...
│
├── enhancements/                      # ← NEW DIRECTORY
│   ├── __init__.py
│   │
│   ├── hallucination/                 # Enhancement 1
│   │   ├── __init__.py
│   │   ├── detector.py                # HallucinationDetector class
│   │   ├── batch_audit.py             # Batch audit script
│   │   └── faithful_filter.py        # Dataset faithfulness filtering
│   │
│   ├── conflict/                      # Enhancement 2
│   │   ├── __init__.py
│   │   ├── event_clusterer.py         # EventClusterer class
│   │   ├── claim_extractor.py         # ClaimExtractor class
│   │   └── conflict_detector.py      # ConflictDetector class
│   │
│   ├── citation/                      # Enhancement 3
│   │   ├── __init__.py
│   │   └── grounder.py                # CitationGrounder class
│   │
│   ├── temporal/                      # Enhancement 4
│   │   ├── __init__.py
│   │   └── timeline_builder.py        # TimelineBuilder class
│   │
│   └── domain/                        # Enhancement 6
│       ├── __init__.py
│       ├── classifier.py              # Domain classifier
│       ├── financial_trainer.py       # Financial LoRA training
│       └── number_loss.py             # NumberPreservationLoss
│
├── evaluation/
│   ├── auto_metrics.py                # Base ROUGE (unchanged)
│   ├── modern_eval.py                 # ← NEW: ModernEvaluator class
│   ├── faithfulness.py                # ← NEW: SummaC evaluation
│   └── results/
│       ├── baseline_comparison.csv
│       ├── hallucination_audit.csv
│       └── modern_metrics.json
│
├── models/ ...                        # Unchanged from base
│
├── app/
│   ├── backend/
│   │   ├── main.py                    # ← UPDATED: new endpoints
│   │   ├── schemas.py                 # ← UPDATED: enhanced response models
│   │   └── model_loader.py            # ← UPDATED: domain adapter support
│   └── frontend/
│       └── streamlit_app.py           # ← UPDATED: enhanced UI with tabs
│
├── deployment/ ...                    # Unchanged
│
├── notebooks/
│   ├── hallucination_analysis.ipynb   # ← NEW
│   ├── conflict_detection_demo.ipynb  # ← NEW
│   └── timeline_demo.ipynb            # ← NEW
│
├── requirements.txt                   # ← UPDATED
├── README.md                          # ← UPDATED
└── MODEL_CARD.md                      # ← UPDATED
```

---

## 10. Updated Timeline

| Phase | Component | Duration | Key Output |
|---|---|---|---|
| 1–2 | Web scraping + EDA | Week 1–3 | Clean dataset |
| 3–4 | T5 fine-tuning | Week 4–6 | Fine-tuned model |
| 5 | Text ranking (base) | Week 6–7 | Hybrid pipeline |
| **E1** | **Hallucination detection** | **Week 7–8** | **Faithfulness auditor** |
| **E2** | **Cross-source conflicts** | **Week 8–9** | **Conflict detector** |
| **E3** | **Citation grounding** | **Week 9** | **Citation linker** |
| **E4** | **Temporal timeline** | **Week 10** | **Timeline builder** |
| **E5** | **Modern evaluation** | **Week 10–11** | **Full eval report** |
| **E6** | **Domain fine-tuning** | **Week 11–12** | **Financial adapter** |
| 7–8 | App + deployment | **Week 12–14** | **Live enhanced app** |

**Total: ~14 weeks**

---

## 11. Final Deliverables & Success Metrics

### 11.1 All Deliverables

**Data & Preprocessing**
- [ ] Custom scraped dataset (60K+ pairs, multi-domain)
- [ ] Faithfulness-filtered training subset
- [ ] Temporal corpus (topic-based, date-stamped)
- [ ] EDA + Dataset card

**Models**
- [ ] Flan-T5-large + LoRA (general summarization)
- [ ] Flan-T5 + Financial LoRA adapter
- [ ] Domain classifier
- [ ] All models on HuggingFace Hub

**Enhancement Modules**
- [ ] `HallucinationDetector` — NLI-based, sentence-level audit
- [ ] `ConflictDetector` — cross-source claim comparison
- [ ] `CitationGrounder` — sentence-level attribution
- [ ] `TimelineBuilder` — temporal narrative tracking
- [ ] `ModernEvaluator` — 6-metric evaluation suite

**Application**
- [ ] FastAPI with 5 endpoints
- [ ] Streamlit UI with 5-tab result view
- [ ] Docker deployment
- [ ] Live demo (HuggingFace Spaces or similar)

**Research Outputs**
- [ ] Full evaluation report (all baselines × all metrics)
- [ ] Hallucination analysis notebook
- [ ] Conflict detection demo notebook
- [ ] Model card + dataset card

### 11.2 Success Metrics

| Metric | Minimum | Target |
|---|---|---|
| ROUGE-2 | > 0.18 | > 0.22 |
| BERTScore F1 | > 0.86 | > 0.89 |
| SummaC faithfulness | > 0.72 | > 0.82 |
| Hallucination detection accuracy | > 75% | > 85% |
| Citation grounding score | > 0.75 | > 0.87 |
| Conflict detection precision | > 70% | > 80% |
| Number preservation rate (financial) | > 85% | > 93% |
| API latency (single article) | < 5s | < 2s |

### 11.3 How to Present This Project

> **Wrong framing:** "I built a news summarizer using T5."
>
> **Right framing:** "I built a hallucination-audited, citation-grounded news intelligence system that detects cross-source conflicts and tracks temporal narrative evolution — with a modern 6-metric evaluation framework that goes beyond ROUGE."

Same codebase. Completely different signal.

---

*Document Version: 2.0 | Status: Enhancement Roadmap | Last Updated: 2026*

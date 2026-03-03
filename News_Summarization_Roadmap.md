# 📰 State-of-the-Art News Summarization System
### Research-Grade + Production-Ready Roadmap using T5 Transformers

> **Project Vision:** Build an end-to-end, research-level news summarization pipeline — from raw web-scraped data to a fine-tuned T5 model deployed in a production application — achieving SOTA performance on abstractive summarization benchmarks.

---

## Table of Contents

1. [Project Architecture Overview](#1-project-architecture-overview)
2. [Technology Stack & Requirements](#2-technology-stack--requirements)
3. [Phase 1 — Web Scraping & Data Collection](#3-phase-1--web-scraping--data-collection)
4. [Phase 2 — EDA & Dataset Preparation](#4-phase-2--eda--dataset-preparation)
5. [Phase 3 — Model Selection & Strategy](#5-phase-3--model-selection--strategy)
6. [Phase 4 — Model Fine-Tuning](#6-phase-4--model-fine-tuning)
7. [Phase 5 — Text-Ranking Integration](#7-phase-5--text-ranking-integration)
8. [Phase 6 — Evaluation & Benchmarking](#8-phase-6--evaluation--benchmarking)
9. [Phase 7 — Production App Development](#9-phase-7--production-app-development)
10. [Phase 8 — Deployment & MLOps](#10-phase-8--deployment--mlops)
11. [Research-Level Enhancements](#11-research-level-enhancements)
12. [Deliverables & Success Metrics](#12-deliverables--success-metrics)
13. [Project Directory Structure](#13-project-directory-structure)
14. [Timeline](#14-timeline)

---

## 1. Project Architecture Overview

```
┌──────────────────────────────────────────────────────────────────┐
│                     DATA PIPELINE                                │
│  Web Scraper → Raw Articles → EDA → Cleaned Dataset → Splits    │
└──────────────────────┬───────────────────────────────────────────┘
                       ↓
┌──────────────────────────────────────────────────────────────────┐
│                     MODEL PIPELINE                               │
│  T5-Base/Large → Fine-Tuning (CNN/DM style) → LexRank Hybrid   │
└──────────────────────┬───────────────────────────────────────────┘
                       ↓
┌──────────────────────────────────────────────────────────────────┐
│                  EVALUATION PIPELINE                             │
│  ROUGE-1/2/L → BERTScore → Faithfulness Score → Human Eval     │
└──────────────────────┬───────────────────────────────────────────┘
                       ↓
┌──────────────────────────────────────────────────────────────────┐
│               PRODUCTION APPLICATION                             │
│  FastAPI Backend → React/Streamlit Frontend → Docker → Cloud    │
└──────────────────────────────────────────────────────────────────┘
```

---

## 2. Technology Stack & Requirements

### Core ML/NLP
| Component | Tool/Library | Purpose |
|---|---|---|
| Model | `google/flan-t5-base`, `t5-large` | Abstractive summarization |
| Fine-tuning | HuggingFace `transformers`, `PEFT/LoRA` | Efficient model tuning |
| Text Ranking | `sumy`, `networkx` | LexRank / TextRank |
| Training | PyTorch + `accelerate` | GPU training loop |
| Evaluation | `rouge_score`, `bert_score`, `sacrebleu` | Metric computation |

### Data Engineering
| Component | Tool | Purpose |
|---|---|---|
| Web Scraping | `scrapy`, `newspaper3k`, `playwright` | Article collection |
| Storage | `pandas`, `HuggingFace datasets`, `sqlite3` | Data management |
| EDA | `matplotlib`, `seaborn`, `wordcloud`, `nltk` | Data analysis |
| Cleaning | `spacy`, `langdetect`, `ftfy` | Text preprocessing |

### Production
| Component | Tool | Purpose |
|---|---|---|
| API | `FastAPI` + `uvicorn` | Backend serving |
| Frontend | `Streamlit` or `React` | User interface |
| Containerization | `Docker`, `docker-compose` | Deployment |
| Model Registry | `MLflow` or `W&B` | Experiment tracking |
| Cloud | AWS/GCP or HuggingFace Spaces | Hosting |

### Python Requirements (`requirements.txt`)
```txt
transformers>=4.40.0
torch>=2.1.0
datasets>=2.18.0
accelerate>=0.29.0
peft>=0.10.0
evaluate>=0.4.1
rouge-score>=0.1.2
bert-score>=0.3.13
sentencepiece>=0.2.0
newspaper3k>=0.2.8
scrapy>=2.11.0
playwright>=1.43.0
sumy>=0.11.0
networkx>=3.2.0
spacy>=3.7.0
langdetect>=1.0.9
ftfy>=6.2.0
pandas>=2.2.0
matplotlib>=3.8.0
seaborn>=0.13.0
wordcloud>=1.9.0
fastapi>=0.110.0
uvicorn>=0.29.0
streamlit>=1.34.0
mlflow>=2.12.0
wandb>=0.16.0
nltk>=3.8.0
scikit-learn>=1.4.0
tqdm>=4.66.0
```

---

## 3. Phase 1 — Web Scraping & Data Collection

> **Goal:** Build a custom, domain-diverse news dataset of ~50,000–100,000 article-summary pairs from scratch.

### 3.1 Target Sources (Diverse Domains)

| Category | Sources |
|---|---|
| General News | BBC, Reuters, AP News, The Guardian, NPR |
| Tech & Science | TechCrunch, MIT Tech Review, Wired, Ars Technica |
| Business | Bloomberg (public), Forbes, Business Insider |
| Politics | Politico, The Hill, Washington Post (public articles) |
| Health | WebMD News, MedPageToday, WHO News |
| Sports | ESPN, Sports Illustrated (public) |
| International | Al Jazeera, DW, France24 |

### 3.2 Scraping Strategy

**Tool Selection:**
- **`newspaper3k`** — for quick single-article extraction (URL → article + summary)
- **`scrapy`** + **`playwright`** — for large-scale, JS-rendered pages
- **`feedparser`** — for RSS feeds (cleanest structured data)

**Scraping Architecture:**
```
RSS Feeds (primary) → newspaper3k parser → article + highlights
     ↓
Sitemap crawling → Scrapy spider → article text + metadata
     ↓
Direct URL list → Playwright (JS pages) → rendered content
```

**Key Fields to Extract:**
```python
{
    "url": "https://...",
    "source": "BBC",
    "category": "politics",
    "title": "...",
    "article_text": "...",        # Full article body
    "highlights": "...",          # Bullet-point summary (if available)
    "author": "...",
    "publish_date": "2024-01-01",
    "word_count": 542,
    "scraped_at": "2024-05-01T10:00:00"
}
```

**Key Scraping Rules:**
- Respect `robots.txt` — always check before scraping
- Rate limit: 1–2 requests/second per domain
- Use rotating user-agents
- Add retry logic with exponential backoff
- Store raw HTML + parsed text separately

### 3.3 Summary/Highlight Extraction Strategy

Since you don't want pre-built datasets, your article–summary pairs must come from:

| Method | How | Sources |
|---|---|---|
| **Native Highlights** | Some news sites include "Key Points" or bullet highlights | CNN, Fox News, AP |
| **RSS Description Field** | RSS feeds provide a short description per article | All RSS sources |
| **Article Lede Extraction** | First 2–3 sentences as extractive pseudo-summary (for training warm-start) | All sources |
| **Meta Description Tag** | `<meta name="description">` usually contains a 1–2 sentence summary | All web sources |

```python
# Priority order for summary extraction:
def get_summary(article):
    if article.meta_description and len(article.meta_description) > 80:
        return article.meta_description
    elif article.summary and len(article.summary) > 50:
        return article.summary  # newspaper3k extracted summary
    else:
        return extract_first_n_sentences(article.text, n=3)  # fallback
```

### 3.4 Data Collection Targets

| Metric | Target |
|---|---|
| Total raw articles | 120,000+ |
| After deduplication | ~90,000 |
| After quality filtering | ~65,000–75,000 |
| Training split | ~60,000 |
| Validation split | ~5,000 |
| Test split | ~5,000 |
| Domain coverage | 7+ categories |
| Source diversity | 15+ unique outlets |

---

## 4. Phase 2 — EDA & Dataset Preparation

> **Goal:** Deeply understand your data, clean it rigorously, and engineer a high-quality dataset.

### 4.1 Exploratory Data Analysis (EDA)

Perform the following analyses and document findings:

**Distribution Analysis:**
```python
# Article length distribution
df['article_word_count'].describe()
df['article_word_count'].hist(bins=100)

# Summary length distribution
df['summary_word_count'].describe()

# Compression ratio (article → summary)
df['compression_ratio'] = df['summary_word_count'] / df['article_word_count']
```

**Key EDA Plots to Generate:**
- [ ] Word count distributions (articles vs summaries)
- [ ] Compression ratio distribution by source/category
- [ ] Summary length vs article length scatter plot
- [ ] Source and category distribution pie charts
- [ ] Publication date timeline distribution
- [ ] Word clouds: top terms in articles vs summaries
- [ ] Average ROUGE score of extractive baseline (first 3 sentences) — sets your baseline floor
- [ ] Vocabulary overlap between article and summary (novel n-grams ratio)
- [ ] Readability scores (Flesch-Kincaid) comparison

**Novelty Analysis (Critical for Abstractive Quality):**
```python
# Measure how abstractive your summaries are
def novel_ngrams_ratio(article, summary, n=2):
    art_ngrams = set(ngrams(article.split(), n))
    sum_ngrams = set(ngrams(summary.split(), n))
    novel = sum_ngrams - art_ngrams
    return len(novel) / max(len(sum_ngrams), 1)
# Target: >30% novel bigrams → truly abstractive dataset
```

### 4.2 Data Cleaning Pipeline

```
Raw Articles
    ↓
[1] Language Detection (keep English only) — langdetect
    ↓
[2] Deduplication (exact + near-duplicate removal) — MinHash / SimHash
    ↓
[3] Length Filtering
       article: 150 ≤ words ≤ 2000
       summary: 20 ≤ words ≤ 150
    ↓
[4] Quality Filters
       - Remove boilerplate / cookie notices
       - Remove articles with >30% special characters
       - Remove incomplete articles (truncated mid-sentence)
    ↓
[5] Text Normalization
       - Unicode normalization (ftfy)
       - Fix HTML entities
       - Normalize whitespace / newlines
    ↓
[6] Content Safety Filter
       - Remove spam / clickbait (keyword blacklist)
    ↓
[7] Final Validation
       - Ensure article ≠ summary (not identical content)
       - Verify compression ratio 0.05–0.40
    ↓
Clean Dataset (HuggingFace DatasetDict)
```

### 4.3 Dataset Formatting

Format your final dataset in HuggingFace `datasets` format:

```python
from datasets import Dataset, DatasetDict

def preprocess_for_t5(example):
    # T5 uses task prefix
    example['input_text'] = f"summarize: {example['article_text']}"
    example['target_text'] = example['summary']
    return example

dataset = DatasetDict({
    'train': train_dataset,
    'validation': val_dataset,
    'test': test_dataset
})

dataset = dataset.map(preprocess_for_t5)
dataset.save_to_disk('./data/processed/news_summarization_dataset')
dataset.push_to_hub('your-username/news-summarization-custom')  # Optional
```

### 4.4 Dataset Quality Report (Deliverable)

Produce a detailed `EDA_Report.html` or Jupyter notebook with:
- Dataset statistics table
- All EDA visualizations
- Cleaning pipeline decisions (with counts at each step)
- Baseline ROUGE scores (extractive vs your summaries)
- Final dataset card (following HuggingFace dataset card format)

---

## 5. Phase 3 — Model Selection & Strategy

> **Goal:** Choose the right T5 variant and design a state-of-the-art training strategy.

### 5.1 T5 Model Variants — Selection Guide

| Model | Parameters | VRAM Needed | Recommended For |
|---|---|---|---|
| `t5-small` | 60M | ~4GB | Rapid prototyping only |
| `t5-base` | 220M | ~8GB | Good baseline |
| `t5-large` | 770M | ~16GB | **Recommended for production** |
| `flan-t5-large` | 770M | ~16GB | **Best starting point (instruction-tuned)** |
| `t5-3b` | 3B | ~40GB | Research-level if resources allow |
| `flan-t5-xl` | 3B | ~40GB | SOTA research level |

**Recommendation:**
> Start with **`google/flan-t5-large`** — it has instruction-following capabilities baked in and will converge faster on your summarization task. Use **LoRA (PEFT)** to make training memory-efficient.

### 5.2 Why Flan-T5 over vanilla T5?

- Pre-trained with instruction tuning on 1800+ tasks
- Better zero-shot and few-shot generalization
- Faster convergence on downstream tasks
- Same architecture = same inference cost

### 5.3 Training Strategy Options

**Option A: Full Fine-Tuning** *(if GPU resources allow)*
- Train all 770M parameters
- Best task-specific performance
- Requires A100/V100 40GB+ GPU

**Option B: LoRA Fine-Tuning** *(Recommended)*
- Train only ~2–5M parameters via low-rank adapters
- Near full fine-tuning performance
- Runs on RTX 3090/4090 (24GB) or Google Colab Pro+

**Option C: Prefix Tuning + Full Fine-Tuning Hybrid**
- Use prefix tuning for initial warm-up
- Switch to selective layer fine-tuning

**→ Adopt Option B (LoRA) as primary strategy with Option A for final best model.**

### 5.4 Hybrid Summarization Architecture

```
                    Input Article
                         │
              ┌──────────▼──────────┐
              │   LexRank/TextRank  │  ← Pre-processing step
              │  (Extract top-K     │    Selects most important
              │   sentences)        │    sentences → reduces noise
              └──────────┬──────────┘
                         │
              ┌──────────▼──────────┐
              │  T5 Fine-Tuned      │  ← Abstractive generation
              │  Summarizer         │    over ranked input
              └──────────┬──────────┘
                         │
              ┌──────────▼──────────┐
              │  Post-Processing    │  ← Length control,
              │  & Reranking        │    deduplication, cleanup
              └──────────┬──────────┘
                         │
                   Final Summary
```

---

## 6. Phase 4 — Model Fine-Tuning

> **Goal:** Achieve ROUGE-2 > 20 and BERTScore F1 > 0.88 on your test set.

### 6.1 Training Configuration

```python
# config.yaml
model:
  name: "google/flan-t5-large"
  max_input_length: 1024
  max_target_length: 150
  
lora:
  r: 16                  # rank
  lora_alpha: 32
  target_modules: ["q", "v"]
  lora_dropout: 0.05
  bias: "none"
  task_type: "SEQ_2_SEQ_LM"

training:
  num_epochs: 5
  batch_size: 8          # per device
  gradient_accumulation: 4  # effective batch = 32
  learning_rate: 3e-4
  warmup_steps: 500
  weight_decay: 0.01
  fp16: true             # mixed precision
  save_strategy: "epoch"
  eval_strategy: "epoch"
  metric_for_best_model: "rouge2"
  load_best_model_at_end: true

generation:
  num_beams: 4
  length_penalty: 2.0
  early_stopping: true
  no_repeat_ngram_size: 3
  min_length: 30
  max_length: 150
```

### 6.2 Custom Training Loop Features

- **Dynamic Length Penalty:** Adjust `length_penalty` based on article length
- **Coverage Mechanism:** Custom loss term to penalize repetition
- **Curriculum Learning:** Train on shorter articles first → longer articles
- **Label Smoothing:** Use `label_smoothing_factor=0.1` to prevent overconfidence

### 6.3 Tokenization

```python
def tokenize_function(examples):
    model_inputs = tokenizer(
        examples['input_text'],
        max_length=1024,
        truncation=True,
        padding='max_length'
    )
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            examples['target_text'],
            max_length=150,
            truncation=True,
            padding='max_length'
        )
    model_inputs['labels'] = labels['input_ids']
    # Replace padding token id's with -100 (ignored in loss)
    model_inputs['labels'] = [
        [(l if l != tokenizer.pad_token_id else -100) for l in label]
        for label in model_inputs['labels']
    ]
    return model_inputs
```

### 6.4 Experiment Tracking with W&B

```python
import wandb
wandb.init(
    project="news-summarization-t5",
    config={
        "model": "flan-t5-large",
        "dataset": "custom-scraped",
        "lora_r": 16,
        "epochs": 5
    }
)
# Log ROUGE scores after each epoch
```

### 6.5 Training Milestones Checklist

- [ ] Baseline: T5 zero-shot ROUGE scores documented
- [ ] Epoch 1: Overfit check on small subset (loss < 2.0)
- [ ] Epoch 2–3: Validation ROUGE-2 > 15
- [ ] Epoch 4–5: Validation ROUGE-2 > 20
- [ ] Best model saved and merged (LoRA → full model)
- [ ] Model pushed to HuggingFace Hub (private repo)

---

## 7. Phase 5 — Text-Ranking Integration

> **Goal:** Use extractive ranking to pre-select key content → feed to T5 for higher-quality abstractive output.

### 7.1 LexRank Implementation

```python
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lex_rank import LexRankSummarizer

def extract_key_sentences(article_text, n_sentences=10):
    """Extract top-N sentences using LexRank as T5 input"""
    parser = PlaintextParser.from_string(article_text, Tokenizer("english"))
    summarizer = LexRankSummarizer()
    sentences = summarizer(parser.document, n_sentences)
    return " ".join([str(s) for s in sentences])
```

### 7.2 TextRank Implementation

```python
import networkx as nx
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

def textrank_sentences(sentences, top_n=10):
    """Semantic TextRank using sentence embeddings"""
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(sentences)
    sim_matrix = cosine_similarity(embeddings)
    
    graph = nx.from_numpy_array(sim_matrix)
    scores = nx.pagerank(graph, alpha=0.85)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    
    top_indices = sorted([idx for idx, _ in ranked[:top_n]])
    return [sentences[i] for i in top_indices]
```

### 7.3 Hybrid Pipeline

```python
def summarize(article_text, model, tokenizer, method='hybrid'):
    if method == 'hybrid':
        # Step 1: Extract key sentences (LexRank)
        key_content = extract_key_sentences(article_text, n_sentences=10)
        input_text = f"summarize: {key_content}"
    else:
        input_text = f"summarize: {article_text[:1024]}"
    
    # Step 2: T5 Abstractive Summary
    inputs = tokenizer(input_text, return_tensors='pt', 
                       max_length=1024, truncation=True)
    outputs = model.generate(
        **inputs,
        max_length=150, min_length=30,
        num_beams=4, length_penalty=2.0,
        no_repeat_ngram_size=3, early_stopping=True
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)
```

---

## 8. Phase 6 — Evaluation & Benchmarking

> **Goal:** Comprehensive, multi-metric evaluation with human evaluation component.

### 8.1 Automatic Metrics

```python
from rouge_score import rouge_scorer
from bert_score import score as bert_score

def evaluate_all(predictions, references):
    # ROUGE
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    rouge_scores = [scorer.score(ref, pred) for pred, ref in zip(predictions, references)]
    
    # BERTScore (semantic similarity)
    P, R, F1 = bert_score(predictions, references, lang='en', verbose=True)
    
    # Novel n-gram ratio (abstractiveness)
    novel_ratios = [novel_ngrams_ratio(ref, pred) for pred, ref in zip(predictions, references)]
    
    return {
        'rouge1_f': mean([s['rouge1'].fmeasure for s in rouge_scores]),
        'rouge2_f': mean([s['rouge2'].fmeasure for s in rouge_scores]),
        'rougeL_f': mean([s['rougeL'].fmeasure for s in rouge_scores]),
        'bertscore_f1': F1.mean().item(),
        'novel_bigram_ratio': mean(novel_ratios)
    }
```

### 8.2 Faithfulness Evaluation

Use NLI-based faithfulness scoring to detect hallucinations:

```python
from transformers import pipeline

nli = pipeline("text-classification", model="cross-encoder/nli-deberta-v3-base")

def faithfulness_score(article, summary):
    """Check if summary is entailed by article (not hallucinated)"""
    result = nli(f"{article[:512]} [SEP] {summary}")
    return result[0]['label'] == 'ENTAILMENT'
```

### 8.3 Baseline Comparisons

| System | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore |
|---|---|---|---|---|
| First-3-sentences (Lead-3) | baseline | baseline | baseline | baseline |
| TextRank only | +X% | +X% | +X% | +X% |
| T5-base zero-shot | +X% | +X% | +X% | +X% |
| T5-base fine-tuned | +X% | +X% | +X% | +X% |
| Flan-T5-large + LoRA | +X% | +X% | +X% | +X% |
| **Hybrid (LexRank + Flan-T5)** | **Target** | **>20** | **Target** | **>0.88** |

*Fill in values during experimentation*

### 8.4 Human Evaluation Protocol (Research Level)

For research credibility, conduct human evaluation on 100 random test samples:

**Rating Dimensions (1–5 scale):**
- **Coherence** — Does the summary read naturally?
- **Relevance** — Does it cover the main points?
- **Conciseness** — No unnecessary information?
- **Faithfulness** — No hallucinated facts?

Use at least 3 annotators per sample. Compute inter-annotator agreement (Krippendorff's alpha > 0.6 = acceptable).

---

## 9. Phase 7 — Production App Development

> **Goal:** Build a polished, fast, user-friendly summarization interface.

### 9.1 FastAPI Backend

```python
# app/main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

app = FastAPI(title="News Summarization API", version="1.0.0")

class ArticleRequest(BaseModel):
    text: str
    max_length: int = 150
    min_length: int = 30
    method: str = "hybrid"  # "hybrid" | "extractive" | "abstractive"

class SummaryResponse(BaseModel):
    summary: str
    word_count_original: int
    word_count_summary: int
    compression_ratio: float
    method_used: str

@app.post("/summarize", response_model=SummaryResponse)
async def summarize_article(request: ArticleRequest):
    if len(request.text.split()) < 50:
        raise HTTPException(400, "Article too short (min 50 words)")
    
    summary = pipeline.summarize(
        request.text,
        max_length=request.max_length,
        min_length=request.min_length,
        method=request.method
    )
    
    return SummaryResponse(
        summary=summary,
        word_count_original=len(request.text.split()),
        word_count_summary=len(summary.split()),
        compression_ratio=len(summary.split()) / len(request.text.split()),
        method_used=request.method
    )

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model": "flan-t5-large"}
```

### 9.2 Streamlit Frontend Features

```
┌─────────────────────────────────────────────┐
│          📰 News Summarizer Pro             │
├─────────────────────────────────────────────┤
│  [ Paste Article Text / Upload .txt / URL ] │
│                                             │
│  Settings:                                  │
│  ├── Summary Length: [Short|Medium|Long]    │
│  ├── Method: [Hybrid|Extractive|Abstract]   │
│  └── Focus: [Auto|Key Facts|Timeline]       │
│                                             │
│  [ Summarize Now → ]                        │
├─────────────────────────────────────────────┤
│  Summary Output:                            │
│  ┌─────────────────────────────────────┐   │
│  │ [Generated Summary Here...]          │   │
│  └─────────────────────────────────────┘   │
│                                             │
│  📊 Stats:                                  │
│  Original: 542 words → Summary: 87 words   │
│  Compression: 84% | ROUGE-2: 0.22          │
│                                             │
│  [ Copy ] [ Download ] [ Try Another ]      │
└─────────────────────────────────────────────┘
```

**Advanced UI Features:**
- URL input → auto-scrape and summarize
- PDF upload support
- Sentence highlighting (show which sentences contributed)
- Side-by-side comparison view
- Batch processing mode (CSV upload)
- Summary length slider
- Readability score display

### 9.3 Model Serving Optimization

```python
# Optimization for production inference
from optimum.onnxruntime import ORTModelForSeq2SeqLM

# Convert to ONNX for 2–3x inference speedup
model = ORTModelForSeq2SeqLM.from_pretrained(
    "your-model-path",
    export=True
)

# Alternatively: quantize for CPU deployment
from transformers import T5ForConditionalGeneration
from torch.quantization import quantize_dynamic

quantized_model = quantize_dynamic(
    model, {torch.nn.Linear}, dtype=torch.qint8
)
```

---

## 10. Phase 8 — Deployment & MLOps

> **Goal:** Containerized, scalable, monitored production system.

### 10.1 Docker Setup

```dockerfile
# Dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Download model at build time
RUN python -c "from transformers import AutoTokenizer, AutoModelForSeq2SeqLM; \
    AutoTokenizer.from_pretrained('your-model-id'); \
    AutoModelForSeq2SeqLM.from_pretrained('your-model-id')"

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

```yaml
# docker-compose.yml
version: '3.8'
services:
  api:
    build: .
    ports: ["8000:8000"]
    environment:
      - MODEL_NAME=your-hf-model-id
      - DEVICE=cpu
    deploy:
      resources:
        limits:
          memory: 8G
  
  streamlit:
    build:
      context: .
      dockerfile: Dockerfile.streamlit
    ports: ["8501:8501"]
    depends_on: [api]
```

### 10.2 MLflow Experiment Tracking

```python
import mlflow

mlflow.set_experiment("news-summarization")

with mlflow.start_run(run_name="flan-t5-large-lora-v1"):
    mlflow.log_params({
        "model": "flan-t5-large",
        "lora_r": 16,
        "epochs": 5,
        "lr": 3e-4,
        "dataset_size": 60000
    })
    mlflow.log_metrics({
        "rouge1": 0.42,
        "rouge2": 0.21,
        "rougeL": 0.39,
        "bertscore_f1": 0.89
    })
    mlflow.log_artifact("model/", artifact_path="model")
```

### 10.3 Deployment Options

| Platform | Cost | GPU | Best For |
|---|---|---|---|
| HuggingFace Spaces | Free–$50/mo | Optional | Demo + showcasing |
| Google Cloud Run | Pay-per-use | CPU | Low traffic API |
| AWS EC2 (g4dn.xlarge) | ~$0.53/hr | T4 GPU | Production traffic |
| Replicate | Pay-per-prediction | GPU | API-first deployment |
| Railway / Render | $5–20/mo | CPU | Side projects |

---

## 11. Research-Level Enhancements

> These additions elevate the project from production-grade to research-grade.

### 11.1 Controllable Summarization

Train T5 to accept control tokens for different summary styles:

```
Input: "summarize length=short style=bullets: [article]"
Input: "summarize length=long style=narrative: [article]"
Input: "summarize focus=timeline: [article]"
```

### 11.2 Multi-Document Summarization

Extend to summarize multiple related articles together:
- Cluster articles by topic (BERTopic)
- Concatenate with separator tokens
- Train on multi-doc pairs

### 11.3 Hallucination Detection & Mitigation

- Integrate `minicheck` or `TRUE` framework for faithfulness scoring
- Post-generation filtering: reject summaries with faithfulness < threshold
- Fact-grounding: link each summary sentence back to source sentences

### 11.4 Domain-Adaptive Fine-Tuning

- Fine-tune separate LoRA adapters per domain (tech, politics, sports)
- Use domain classifier to route articles to correct adapter
- Measure per-domain ROUGE improvement

### 11.5 Efficient Inference with Speculative Decoding

```python
# Use smaller T5-small as draft model, T5-large as verifier
# ~3x speedup with same quality
from transformers import T5ForConditionalGeneration

draft_model = T5ForConditionalGeneration.from_pretrained("t5-small")
target_model = T5ForConditionalGeneration.from_pretrained("your-finetuned-large")
```

### 11.6 Dataset Contribution

- Package your custom scraped dataset with a dataset card
- Push to HuggingFace Hub as open-source contribution
- Write a technical report / arxiv-style paper about your dataset

---

## 12. Deliverables & Success Metrics

### 12.1 Technical Deliverables

- [ ] **Custom Dataset** — 60K+ article-summary pairs, cleaned, EDA documented, HF Dataset format
- [ ] **EDA Report** — Jupyter notebook with full analysis and visualizations
- [ ] **Fine-tuned Model** — Flan-T5-large + LoRA weights, pushed to HuggingFace Hub
- [ ] **Hybrid Summarization Pipeline** — LexRank + T5 inference module
- [ ] **Evaluation Report** — ROUGE, BERTScore, faithfulness, human eval results
- [ ] **FastAPI Backend** — Production REST API with health checks and error handling
- [ ] **Streamlit Frontend** — Interactive demo with all features
- [ ] **Docker Deployment** — Containerized app with docker-compose
- [ ] **MLflow Tracking** — All experiments logged and reproducible
- [ ] **Technical Documentation** — README, API docs, model card, dataset card

### 12.2 Performance Targets

| Metric | Minimum Target | SOTA Target |
|---|---|---|
| ROUGE-1 F1 | > 0.38 | > 0.44 |
| ROUGE-2 F1 | > 0.18 | > 0.22 |
| ROUGE-L F1 | > 0.35 | > 0.40 |
| BERTScore F1 | > 0.86 | > 0.89 |
| Faithfulness Score | > 0.75 | > 0.85 |
| Inference Latency | < 5 sec | < 2 sec |
| Compression Ratio | ~60% | 55–65% |
| API Uptime | 99% | 99.9% |

### 12.3 Research Contributions

- [ ] Novel custom dataset from multi-source web scraping
- [ ] Hybrid extractive-abstractive pipeline evaluation
- [ ] Domain-adaptive LoRA analysis
- [ ] Faithfulness vs. ROUGE tradeoff study
- [ ] Human evaluation study

---

## 13. Project Directory Structure

```
news-summarization/
│
├── data/
│   ├── raw/                    # Raw scraped articles (JSON)
│   ├── processed/              # Cleaned HuggingFace dataset
│   ├── eda/                    # EDA outputs, plots, reports
│   └── splits/                 # train / val / test CSVs
│
├── scraping/
│   ├── spiders/                # Scrapy spiders per source
│   ├── rss_scraper.py          # RSS feed collector
│   ├── article_parser.py       # newspaper3k parser
│   └── pipeline.py             # End-to-end scraping pipeline
│
├── eda/
│   ├── 01_basic_stats.ipynb
│   ├── 02_length_analysis.ipynb
│   ├── 03_novelty_analysis.ipynb
│   ├── 04_baseline_rouge.ipynb
│   └── eda_report.html
│
├── models/
│   ├── t5_finetuning/
│   │   ├── train.py            # Main training script
│   │   ├── config.yaml         # Training hyperparameters
│   │   ├── dataset.py          # DataLoader
│   │   └── evaluate.py         # Evaluation loop
│   ├── text_ranking/
│   │   ├── lexrank.py
│   │   └── textrank.py
│   └── pipeline.py             # Hybrid summarization pipeline
│
├── evaluation/
│   ├── auto_metrics.py         # ROUGE, BERTScore
│   ├── faithfulness.py         # NLI-based faithfulness
│   └── human_eval/             # Human evaluation templates
│
├── app/
│   ├── backend/
│   │   ├── main.py             # FastAPI app
│   │   ├── schemas.py
│   │   └── model_loader.py
│   └── frontend/
│       └── streamlit_app.py
│
├── deployment/
│   ├── Dockerfile
│   ├── Dockerfile.streamlit
│   ├── docker-compose.yml
│   └── .env.example
│
├── experiments/                # MLflow / W&B logs
├── notebooks/                  # Research notebooks
├── tests/                      # Unit + integration tests
│
├── requirements.txt
├── setup.py
├── README.md
├── MODEL_CARD.md
└── DATASET_CARD.md
```

---

## 14. Timeline

| Phase | Duration | Key Output |
|---|---|---|
| **Phase 1** — Web Scraping | Week 1–2 | 100K+ raw articles |
| **Phase 2** — EDA & Cleaning | Week 3 | Clean dataset + EDA report |
| **Phase 3** — Model Setup | Week 3–4 | Training environment ready |
| **Phase 4** — Fine-Tuning | Week 4–6 | Fine-tuned Flan-T5 model |
| **Phase 5** — Hybrid Pipeline | Week 6–7 | LexRank + T5 pipeline |
| **Phase 6** — Evaluation | Week 7–8 | Full evaluation report |
| **Phase 7** — App Development | Week 8–10 | FastAPI + Streamlit app |
| **Phase 8** — Deployment | Week 10–11 | Dockerized + deployed |
| **Research Enhancements** | Week 11–12 | Controllable summarization, paper |

**Total: ~12 weeks (3 months) for full research + production grade**

---

## Quick Start — Getting Your Environment Ready

```bash
# 1. Clone your project
git clone https://github.com/your-username/news-summarization.git
cd news-summarization

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m nltk.downloader punkt stopwords

# 4. Start scraping
python scraping/pipeline.py --sources bbc reuters guardian --limit 5000

# 5. Run EDA
jupyter notebook eda/01_basic_stats.ipynb

# 6. Start fine-tuning
python models/t5_finetuning/train.py --config models/t5_finetuning/config.yaml

# 7. Launch app
docker-compose up --build
# → API: http://localhost:8000/docs
# → App: http://localhost:8501
```

---

*This roadmap is designed to be a living document — update metrics, results, and decisions as the project progresses.*

---
**Author:** [Your Name] | **Version:** 1.0 | **Last Updated:** 2026

# 🗞️ News Summarization NLP

An end-to-end **news summarization pipeline** combining data scraping, NLP preprocessing, model fine-tuning, and a production-ready web application with 6 advanced enhancements.

## Architecture

```
Scraping (15 RSS sources) → Cleaning (7-step pipeline) → Dataset Building
    → T5-small Fine-Tuning (LoRA) → Hybrid Pipeline (LexRank + T5)
    → 6 Enhancements → FastAPI API (7 endpoints) → Streamlit UI
```

## Features

| Feature | Description |
|---------|-------------|
| **RSS Scraping** | 15+ news sources (BBC, Reuters, Guardian, TechCrunch, etc.) |
| **Data Cleaning** | 7-step pipeline: language filter, MinHash dedup, quality checks |
| **Fine-Tuning** | T5-small + LoRA (0.97% trainable params) on CNN/DailyMail |
| **Hybrid Pipeline** | LexRank extractive → T5 abstractive summarization |
| **Hallucination Detection** | NLI-based faithfulness audit per sentence |
| **Conflict Detection** | Cross-source fact agreement/contradiction analysis |
| **Citation Grounding** | Links summary sentences to source evidence |
| **Timeline Analysis** | Tracks story evolution across time |
| **Domain Adaptation** | Auto-classifies domain (tech, finance, sports, etc.) |
| **Modern Evaluation** | ROUGE, BERTScore, SummaC, novel n-gram analysis |

## Project Structure

```
├── scraping/               # RSS scraping + article parsing
│   ├── config.py           # 15 RSS sources, rate limits, user-agents
│   ├── rss_scraper.py      # feedparser-based RSS collection
│   ├── article_parser.py   # newspaper3k full-text extraction
│   └── pipeline.py         # End-to-end scraping orchestrator
├── data/
│   ├── cleaning.py         # 7-step cleaning pipeline
│   ├── dataset_builder.py  # HuggingFace DatasetDict builder
│   └── augment.py          # CNN/DailyMail augmentation script
├── models/
│   ├── t5_finetuning/
│   │   ├── train.py        # LoRA fine-tuning with coverage loss
│   │   ├── train_colab.ipynb  # Google Colab GPU training notebook
│   │   ├── dataset.py      # Tokenization + curriculum learning
│   │   ├── evaluate.py     # ROUGE + BERTScore evaluation
│   │   └── config.yaml     # Training hyperparameters
│   ├── text_ranking/
│   │   ├── lexrank.py      # TF-IDF + power method ranking
│   │   └── textrank.py     # Semantic TextRank with embeddings
│   └── pipeline.py         # Hybrid summarization (3 modes)
├── enhancements/
│   ├── hallucination/      # NLI faithfulness audit
│   ├── conflict/           # Cross-source contradiction detection
│   ├── citation/           # Source sentence grounding
│   ├── temporal/           # Timeline & story evolution
│   └── domain/             # Zero-shot domain classification
├── evaluation/
│   ├── auto_metrics.py     # ROUGE, BERTScore, novel n-grams
│   ├── faithfulness.py     # NLI-based faithfulness scoring
│   └── human_eval/         # Human evaluation rubrics
├── app/
│   ├── backend/
│   │   ├── main.py         # FastAPI with 7 endpoints
│   │   ├── model_loader.py # Singleton model manager
│   │   └── schemas.py      # Pydantic request/response models
│   └── frontend/
│       └── streamlit_app.py  # Streamlit UI (3 modes, 4 tabs)
├── deployment/
│   ├── Dockerfile          # API container
│   ├── Dockerfile.streamlit # Frontend container
│   └── docker-compose.yml  # Multi-container orchestration
├── eda/                    # Exploratory data analysis
├── run_pipeline.py         # End-to-end pipeline runner
├── utils.py                # Shared utility functions
├── requirements.txt        # Python dependencies
└── setup.py                # Package setup
```

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Application
```bash
# Terminal 1: Start API
uvicorn app.backend.main:app --host 0.0.0.0 --port 8000

# Terminal 2: Start Frontend
streamlit run app/frontend/streamlit_app.py --server.port 8501
```

### 3. Open in Browser
- **Frontend:** http://localhost:8501
- **API Docs:** http://localhost:8000/docs

## Training

### Option A: Google Colab (Recommended, ~30 min)
Upload `models/t5_finetuning/train_colab.ipynb` to Google Colab with T4 GPU.

### Option B: Local CPU (~2+ hours)
```bash
python data/augment.py --train-size 1000
python -m models.t5_finetuning.train --config models/t5_finetuning/config.yaml
```

### Data Pipeline
```bash
# Scrape articles
python scraping/pipeline.py

# Clean and build dataset
python data/cleaning.py --input data/raw/parsed_articles.json
python data/dataset_builder.py --input data/processed/cleaned_articles.csv

# Augment with CNN/DailyMail
python data/augment.py --train-size 3000
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/summarize` | POST | Summarize article text |
| `/summarize-url` | POST | Scrape URL and summarize |
| `/multi-summarize` | POST | Multi-source conflict analysis |
| `/timeline` | POST | Timeline evolution analysis |
| `/evaluate` | POST | Run evaluation metrics |
| `/health` | GET | System status |
| `/domains` | GET | Available domain adapters |

## Tech Stack

| Component | Technology |
|-----------|-----------|
| **Summarization** | T5-small (LoRA), distilbart-cnn-12-6 |
| **Text Ranking** | LexRank, Semantic TextRank |
| **NLI** | cross-encoder/nli-MiniLM2-L6-H768 |
| **Embeddings** | all-MiniLM-L6-v2 |
| **API** | FastAPI + Uvicorn |
| **Frontend** | Streamlit |
| **Training** | HuggingFace Transformers + PEFT |
| **Data** | feedparser, newspaper3k, HuggingFace Datasets |
| **Evaluation** | ROUGE, BERTScore, SummaC |

## License

MIT

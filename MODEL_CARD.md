# Model Card: News Summarization Flan-T5-Large + LoRA

## Model Details

- **Model**: `google/flan-t5-large` fine-tuned with LoRA adapters
- **Parameters**: 770M base + ~4M trainable (LoRA r=16, α=32)
- **Task**: Abstractive news article summarization
- **Language**: English
- **Framework**: PyTorch + HuggingFace Transformers + PEFT

## Training Data

- Custom web-scraped dataset from 15+ news sources
- ~60,000 training pairs after cleaning pipeline
- Sources: BBC, Reuters, Guardian, TechCrunch, ESPN, Al Jazeera, etc.
- 7+ domain categories (general, tech, business, politics, health, sports, international)

## Training Procedure

- **Method**: LoRA fine-tuning (rank=16, target: Q, V projections)
- **Epochs**: 5
- **Optimizer**: AdamW with warmup (500 steps) and weight decay (0.01)
- **Learning Rate**: 3e-4
- **Batch Size**: 32 effective (8 × 4 gradient accumulation)
- **Precision**: FP16 mixed precision
- **Curriculum**: Short articles first, progressively longer
- **Loss**: Cross-entropy with label smoothing (0.1) + coverage penalty

## Evaluation

Fill in actual values after training:

| Metric | Value |
|---|---|
| ROUGE-1 F1 | TBD |
| ROUGE-2 F1 | TBD |
| ROUGE-L F1 | TBD |
| BERTScore F1 | TBD |
| Faithfulness Score | TBD |
| Novel Bigram Ratio | TBD |

## Intended Use

- Summarizing English news articles (150–2000 words)
- Deployed via FastAPI + Streamlit application
- Hybrid mode: LexRank pre-selection → T5 abstractive generation

## Limitations

- English only
- Best for articles in the 150–2000 word range
- May hallucinate facts not present in the source article
- Performance may vary across domains not well represented in training data

## Ethical Considerations

- Model should not be used to generate misleading summaries
- Faithfulness scoring should accompany all production summaries
- Training data respects robots.txt and rate limits from source websites

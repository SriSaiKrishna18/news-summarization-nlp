"""
Enhanced FastAPI Backend — Production REST API for news summarization.

Endpoints:
  POST /summarize        — Summarize article text with faithfulness audit + citations
  POST /summarize-url    — Scrape URL and summarize
  POST /multi-summarize  — Cross-source conflict detection + unified summary
  POST /timeline         — Temporal story evolution
  POST /evaluate         — Full metric evaluation
  GET  /health           — Health check
  GET  /domains          — Available domain adapters
"""

import os
import sys
import time
import logging

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from app.backend.schemas import (
    ArticleRequest, URLRequest, MultiArticleRequest, TimelineRequest,
    EvaluateRequest, EnhancedSummaryResponse, SummaryResponse,
    HealthResponse, FaithfulnessSentence, CitationLink,
    ConflictReport, TimelineEvent,
)

app = FastAPI(
    title="News Intelligence System",
    description="Hallucination-audited, citation-grounded news summarization API",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global model holders (loaded on startup) ──
summarizer = None
hallucination_detector = None
citation_grounder = None
conflict_detector = None
domain_classifier = None


@app.on_event("startup")
async def load_models():
    """Initialize model holders — all heavy loading is LAZY (on first request).
    This prevents Windows OOM from loading all models simultaneously."""
    global summarizer, hallucination_detector, citation_grounder
    global conflict_detector, domain_classifier

    logger.info("Initializing model holders (lazy loading)...")

    # Model loader (singleton) — lazy: loads on first .generate() call
    try:
        from app.backend.model_loader import model_manager
        summarizer = model_manager  # does NOT call .load() here
        logger.info("Summarizer initialized (lazy)")
    except Exception as e:
        logger.warning(f"Summarizer not available: {e}")

    # Enhancement 1: Hallucination detector — lazy: loads NLI on first .audit()
    try:
        from enhancements.hallucination.detector import HallucinationDetector
        hallucination_detector = HallucinationDetector(device=-1)
        logger.info("Hallucination detector initialized (lazy)")
    except Exception as e:
        logger.warning(f"Hallucination detector not available: {e}")

    # Enhancement 3: Citation grounder — lazy: loads embedder on first .ground()
    try:
        from enhancements.citation.grounder import CitationGrounder
        citation_grounder = CitationGrounder()
        logger.info("Citation grounder initialized (lazy)")
    except Exception as e:
        logger.warning(f"Citation grounder not available: {e}")

    # Enhancement 2: Conflict detector — lazy: loads NLI on first .detect_conflicts()
    try:
        from enhancements.conflict.detector import ConflictDetector as CD
        conflict_detector = CD(device=-1)
        logger.info("Conflict detector initialized (lazy)")
    except Exception as e:
        logger.warning(f"Conflict detector not available: {e}")

    # Enhancement 6: Domain classifier — lazy: loads embedder on first .classify()
    try:
        from enhancements.domain.adaptive import DomainClassifier
        domain_classifier = DomainClassifier()
        logger.info("Domain classifier initialized (lazy)")
    except Exception as e:
        logger.warning(f"Domain classifier not available: {e}")

    logger.info("All model holders initialized — heavy models load on first request")


@app.post("/summarize", response_model=EnhancedSummaryResponse)
async def summarize(request: ArticleRequest):
    """Summarize article text with optional faithfulness audit and citations."""
    start = time.time()

    # Generate summary
    if summarizer:
        try:
            summary_text = summarizer.generate(
                request.text,
                max_length=request.max_length,
                min_length=request.min_length,
            )
        except Exception as e:
            logger.warning(f"Model generation failed: {e}")
            sentences = request.text.split(".")[:3]
            summary_text = ". ".join(s.strip() for s in sentences if s.strip()) + "."
    else:
        # Fallback: extractive first-3-sentences
        sentences = request.text.split(".")[:3]
        summary_text = ". ".join(s.strip() for s in sentences if s.strip()) + "."

    # Domain classification
    domain = "general"
    if domain_classifier:
        try:
            domain = domain_classifier.classify(request.text)
        except Exception:
            pass

    # Word counts
    wc_orig = len(request.text.split())
    wc_summ = len(summary_text.split())
    compression = round(wc_summ / max(wc_orig, 1), 3)

    response = EnhancedSummaryResponse(
        summary=summary_text,
        domain=domain,
        compression_ratio=compression,
        word_count_original=wc_orig,
        word_count_summary=wc_summ,
        method_used=request.method,
    )

    # Enhancement 1: Faithfulness audit
    if request.run_audit and hallucination_detector:
        try:
            audit = hallucination_detector.audit(request.text, summary_text)
            response.faithfulness_score = audit["faithfulness_score"]
            response.faithfulness_audit = [
                FaithfulnessSentence(**s) for s in audit["sentences"]
            ]
        except Exception as e:
            logger.warning(f"Audit failed: {e}")

    # Enhancement 3: Citation grounding
    if request.run_citations and citation_grounder:
        try:
            grounding = citation_grounder.ground(request.text, summary_text)
            response.overall_grounding_score = grounding["overall_grounding_score"]
            response.citation_grounding = [
                CitationLink(
                    summary_sentence=gs["summary_sentence"],
                    source_sentences=[c["source_sentence"] for c in gs["citations"]],
                    similarity_scores=[c["similarity_score"] for c in gs["citations"]],
                    is_grounded=gs["is_grounded"],
                )
                for gs in grounding["grounded_sentences"]
            ]
        except Exception as e:
            logger.warning(f"Citation grounding failed: {e}")

    response.processing_time_seconds = round(time.time() - start, 2)
    return response


@app.post("/summarize-url", response_model=EnhancedSummaryResponse)
async def summarize_url(request: URLRequest):
    """Scrape a URL and summarize with enhancements."""
    try:
        from scraping.article_parser import parse_article
        parsed = parse_article(request.url)
        if not parsed:
            raise HTTPException(status_code=400, detail="Could not parse article from URL")
        # parse_article returns 'article_text' as the key
        article_text = parsed.get("article_text") or parsed.get("text", "")
        if not article_text or len(article_text) < 100:
            raise HTTPException(status_code=400, detail="Article text too short or empty")
    except ImportError:
        raise HTTPException(status_code=500, detail="Article parser not available — install newspaper3k")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"URL parsing failed: {str(e)}")

    article_req = ArticleRequest(
        text=article_text,
        max_length=request.max_length,
        min_length=request.min_length,
        method=request.method,
        run_audit=request.run_audit,
    )
    response = await summarize(article_req)
    response.title = parsed.get("title")
    return response


@app.post("/multi-summarize")
async def multi_summarize(request: MultiArticleRequest):
    """Cross-source conflict detection + unified summary."""
    start = time.time()

    if not conflict_detector:
        raise HTTPException(status_code=503, detail="Conflict detector not loaded")

    # Detect conflicts
    report = conflict_detector.detect_conflicts(request.articles)

    # Generate individual summaries
    summaries = []
    for article in request.articles:
        if summarizer:
            try:
                s = summarizer.generate(article["text"], max_length=request.max_length)
                summaries.append(s)
            except Exception:
                summaries.append(article["text"][:200])
        else:
            summaries.append(article["text"][:200])

    return {
        "conflict_report": report,
        "individual_summaries": [
            {"source": a.get("source", "unknown"), "summary": s}
            for a, s in zip(request.articles, summaries)
        ],
        "processing_time_seconds": round(time.time() - start, 2),
    }


@app.post("/timeline")
async def timeline(request: TimelineRequest):
    """Build temporal story evolution timeline."""
    start = time.time()

    try:
        from enhancements.temporal.timeline_builder import TimelineBuilder
        builder = TimelineBuilder()
    except ImportError:
        raise HTTPException(status_code=503, detail="Timeline builder not available")

    def summarize_fn(text):
        if summarizer:
            try:
                return summarizer.generate(text, max_length=100)
            except Exception:
                return text[:100]
        return text[:100]

    result = builder.build_timeline(request.articles, summarizer_fn=summarize_fn)
    result["processing_time_seconds"] = round(time.time() - start, 2)
    return result


@app.post("/evaluate")
async def evaluate(request: EvaluateRequest):
    """Run full evaluation metrics on article-summary pair."""
    try:
        from evaluation.modern_eval import ModernEvaluator
        evaluator = ModernEvaluator(use_gpu=False)
    except ImportError:
        raise HTTPException(status_code=503, detail="Evaluation module not available")

    results = {}

    # ROUGE + BERTScore (if reference provided)
    if request.reference:
        rouge = evaluator.compute_rouge([request.summary], [request.reference])
        results.update(rouge)
        bertscore = evaluator.compute_bertscore([request.summary], [request.reference])
        results.update(bertscore)

    # SummaC
    summac = evaluator.compute_summac([request.article], [request.summary])
    results.update(summac)

    # Novelty
    novelty = evaluator.compute_novelty([request.article], [request.summary])
    results.update(novelty)

    # Faithfulness
    if hallucination_detector:
        audit = hallucination_detector.audit(request.article, request.summary)
        results["faithfulness_score"] = audit["faithfulness_score"]

    # Citation grounding
    if citation_grounder:
        grounding = citation_grounder.ground(request.article, request.summary)
        results["grounding_score"] = grounding["overall_grounding_score"]

    return results


@app.get("/health", response_model=HealthResponse)
async def health():
    """System health check."""
    enhancements = []
    if hallucination_detector:
        enhancements.append("hallucination_detection")
    if conflict_detector:
        enhancements.append("conflict_detection")
    if citation_grounder:
        enhancements.append("citation_grounding")
    if domain_classifier:
        enhancements.append("domain_classification")

    return HealthResponse(
        status="healthy",
        model=os.environ.get("MODEL_PATH", "t5-small"),
        device="cpu",
        version="2.0.0",
        enhancements=enhancements,
    )


@app.get("/domains")
async def domains():
    """List available domain adapters."""
    if domain_classifier:
        return {"domains": domain_classifier.DOMAINS, "classifier": "zero-shot"}
    return {"domains": ["general"], "classifier": "none"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

"""
News Intelligence System — Production Streamlit Frontend.

Modes: Single Article (text + URL) | Multi-Source | Timeline
Results: Summary | Faithfulness Audit | Citations | Metrics
"""

import streamlit as st
import requests
import time

# ── Page Config ──
st.set_page_config(
    page_title="News Intelligence System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Refined CSS ──
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* Global */
    * { font-family: 'Inter', sans-serif; }
    .stApp { background: #0f0f1a; }

    /* Hero Header */
    .hero {
        background: linear-gradient(135deg, #0d0d2b 0%, #1a103c 40%, #2d1b69 100%);
        border: 1px solid rgba(139, 92, 246, 0.2);
        border-radius: 20px;
        padding: 2.2rem 2.8rem;
        margin-bottom: 1.8rem;
        position: relative;
        overflow: hidden;
    }
    .hero::before {
        content: '';
        position: absolute;
        top: -50%; left: -50%;
        width: 200%; height: 200%;
        background: radial-gradient(circle at 70% 30%, rgba(139,92,246,0.08) 0%, transparent 50%);
    }
    .hero h1 {
        font-size: 2.2rem; font-weight: 800; margin: 0 0 0.4rem 0;
        background: linear-gradient(135deg, #c084fc, #818cf8, #6ee7b7);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        position: relative;
    }
    .hero p {
        color: rgba(255,255,255,0.55); font-size: 0.88rem;
        margin: 0; position: relative; letter-spacing: 0.5px;
    }

    /* Stat Cards */
    .metrics-row { display: flex; gap: 0.8rem; margin: 1rem 0 1.5rem 0; }
    .metric-card {
        flex: 1;
        background: linear-gradient(145deg, rgba(30,30,50,0.9), rgba(20,20,35,0.9));
        border: 1px solid rgba(139, 92, 246, 0.12);
        border-radius: 14px;
        padding: 1.1rem;
        text-align: center;
    }
    .metric-val {
        font-size: 1.6rem; font-weight: 800;
        background: linear-gradient(135deg, #c084fc, #818cf8);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        line-height: 1.3;
    }
    .metric-label {
        font-size: 0.72rem; color: rgba(255,255,255,0.4);
        text-transform: uppercase; letter-spacing: 1px; margin-top: 0.2rem;
    }

    /* Summary Box */
    .summary-box {
        background: linear-gradient(135deg, rgba(139,92,246,0.06), rgba(99,102,241,0.04));
        border-left: 3px solid #8b5cf6;
        padding: 1.5rem 1.8rem;
        border-radius: 0 14px 14px 0;
        font-size: 1.02rem;
        line-height: 1.85;
        color: rgba(255,255,255,0.88);
    }

    /* Verdicts */
    .verdict-supported { color: #4ade80; font-weight: 600; }
    .verdict-contradicted { color: #f87171; font-weight: 600; }
    .verdict-unverified { color: #fbbf24; font-weight: 600; }

    /* Sentence Cards */
    .sent-card {
        background: rgba(255,255,255,0.02);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin: 0.5rem 0;
    }
    .sent-card.supported { border-left: 3px solid #4ade80; }
    .sent-card.contradicted { border-left: 3px solid #f87171; }
    .sent-card.unverified { border-left: 3px solid #fbbf24; }

    /* Citation */
    .cite-card {
        background: rgba(139,92,246,0.04);
        border: 1px solid rgba(139,92,246,0.12);
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin: 0.5rem 0;
    }
    .cite-source {
        font-size: 0.82rem; color: rgba(255,255,255,0.45);
        margin-top: 0.4rem; padding-left: 1rem;
        border-left: 2px solid rgba(139,92,246,0.3);
    }

    /* Domain Badge */
    .domain-badge {
        display: inline-block;
        background: linear-gradient(135deg, #8b5cf6, #6366f1);
        color: white;
        padding: 0.25rem 0.8rem;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        text-transform: uppercase;
    }

    /* Enhancement Explainer */
    .enhance-card {
        background: rgba(255,255,255,0.02);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin: 0.4rem 0;
    }
    .enhance-icon { font-size: 1.3rem; margin-right: 0.5rem; }
    .enhance-title { font-weight: 600; color: #c084fc; }
    .enhance-desc { font-size: 0.85rem; color: rgba(255,255,255,0.55); margin-top: 0.3rem; }

    /* Footer */
    .footer {
        text-align: center; padding: 1rem 0;
        color: rgba(255,255,255,0.25); font-size: 0.75rem;
        border-top: 1px solid rgba(255,255,255,0.05);
        margin-top: 2rem;
    }

    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display: none;}
</style>
""", unsafe_allow_html=True)

API_URL = "http://localhost:8000"


def call_api(endpoint: str, data: dict, timeout: int = 300):
    """Call the FastAPI backend with generous timeout for CPU inference."""
    try:
        resp = requests.post(f"{API_URL}{endpoint}", json=data, timeout=timeout)
        if resp.status_code == 200:
            return resp.json()
        else:
            st.error(f"API Error {resp.status_code}: {resp.text}")
            return None
    except requests.exceptions.ReadTimeout:
        st.error("⏱️ Request timed out — model inference takes time on CPU. Try again with shorter text or disable audit/citations.")
        return None
    except requests.ConnectionError:
        st.error("🔌 Backend not running. Start with: `uvicorn app.backend.main:app --port 8000`")
        return None


def render_stats_row(result):
    """Render the 5-metric stats row."""
    wco = result.get("word_count_original", 0)
    wcs = result.get("word_count_summary", 0)
    cr = result.get("compression_ratio", 0)
    fs = result.get("faithfulness_score")
    gs = result.get("overall_grounding_score")
    html = f"""
    <div class="metrics-row">
        <div class="metric-card"><div class="metric-val">{wco}</div><div class="metric-label">Source Words</div></div>
        <div class="metric-card"><div class="metric-val">{wcs}</div><div class="metric-label">Summary Words</div></div>
        <div class="metric-card"><div class="metric-val">{cr:.0%}</div><div class="metric-label">Compression</div></div>
        <div class="metric-card"><div class="metric-val">{f'{fs:.0%}' if fs is not None else '—'}</div><div class="metric-label">Faithfulness</div></div>
        <div class="metric-card"><div class="metric-val">{f'{gs:.0%}' if gs is not None else '—'}</div><div class="metric-label">Grounding</div></div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_full_results(result):
    """Render the full tabbed results for a summarization response."""
    render_stats_row(result)

    tab_sum, tab_audit, tab_cite, tab_metrics = st.tabs([
        "📋 Summary", "🔬 Faithfulness Audit", "📎 Citation Grounding", "📊 Metrics"
    ])

    with tab_sum:
        domain = result.get('domain', 'general')
        st.markdown(f'<span class="domain-badge">{domain}</span>', unsafe_allow_html=True)
        st.markdown(f'<div class="summary-box">{result["summary"]}</div>', unsafe_allow_html=True)
        st.caption(f"Method: {result.get('method_used', 'hybrid')} · "
                   f"Model: {result.get('model_used', 't5-small')} · "
                   f"Time: {result.get('processing_time_seconds', 0):.1f}s")

    with tab_audit:
        audit = result.get("faithfulness_audit", [])
        if audit:
            st.markdown("Each summary sentence is checked against the source for factual consistency using NLI:")
            for sent in audit:
                v = sent["verdict"]
                icon = {"SUPPORTED": "✅", "CONTRADICTED": "❌", "UNVERIFIED": "⚠️"}.get(v, "❓")
                css_class = v.lower()
                conf = sent.get("confidence", 0)
                st.markdown(
                    f'<div class="sent-card {css_class}">'
                    f'{icon} <span class="verdict-{css_class}">{v}</span> '
                    f'<span style="color:rgba(255,255,255,0.4);font-size:0.82rem">(confidence: {conf:.2f})</span>'
                    f'<br><span style="color:rgba(255,255,255,0.75)">{sent["text"]}</span>'
                    f'</div>',
                    unsafe_allow_html=True
                )
        else:
            st.info("Enable **Run Faithfulness Audit** in the sidebar to check each sentence against the source.")

    with tab_cite:
        cites = result.get("citation_grounding", [])
        if cites:
            st.markdown("Each summary sentence is linked to the source sentence it came from:")
            for cit in cites:
                grounded = "✅ Grounded" if cit["is_grounded"] else "⚠️ Ungrounded"
                st.markdown(
                    f'<div class="cite-card">'
                    f'<strong>{grounded}</strong>: "{cit["summary_sentence"]}"'
                    f'</div>',
                    unsafe_allow_html=True
                )
                for src, score in zip(cit.get("source_sentences", []), cit.get("similarity_scores", [])):
                    st.markdown(
                        f'<div class="cite-source">↳ {src[:150]}{"..." if len(src)>150 else ""} '
                        f'<em>(similarity: {score:.2f})</em></div>',
                        unsafe_allow_html=True
                    )
        else:
            st.info("Enable **Run Citation Grounding** in the sidebar to trace each sentence back to its source.")

    with tab_metrics:
        metrics = {k: v for k, v in result.items()
                   if k in ["faithfulness_score", "overall_grounding_score",
                            "compression_ratio", "domain", "processing_time_seconds",
                            "word_count_original", "word_count_summary", "method_used"]}
        st.json(metrics)


# ── Hero ──
st.markdown("""
<div class="hero">
    <h1>🧠 News Intelligence System</h1>
    <p>Hallucination-Audited · Citation-Grounded · Cross-Source Analysis · Temporal Tracking</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ──
with st.sidebar:
    st.markdown("## ⚙️ Analysis Settings")
    mode = st.radio(
        "Mode",
        ["📄 Single Article", "🔀 Multi-Source", "📅 Timeline"],
        index=0,
    )

    st.divider()
    st.markdown("#### Summarization")
    method = st.selectbox("Method", ["hybrid", "abstractive", "extractive"],
                          help="Hybrid = extractive ranking → abstractive T5")
    col_min, col_max = st.columns(2)
    with col_min:
        min_length = st.number_input("Min words", 10, 200, 30, step=10,
                                     help="Minimum summary length in tokens")
    with col_max:
        max_length = st.number_input("Max words", 50, 500, 150, step=10,
                                     help="Maximum summary length in tokens")

    st.divider()
    st.markdown("#### Enhancements")
    run_audit = st.checkbox("🔬 Faithfulness Audit", value=False,
                            help="NLI-based sentence-level check against source")
    run_citations = st.checkbox("📎 Citation Grounding", value=False,
                                help="Link each summary sentence to source sentences")

    st.divider()
    with st.expander("ℹ️ What do the enhancements do?"):
        st.markdown("""
<div class="enhance-card"><span class="enhance-icon">🔬</span><span class="enhance-title">Faithfulness Audit</span>
<div class="enhance-desc">Checks each summary sentence against the source using Natural Language Inference. Detects hallucinations — claims not supported by the article.</div></div>

<div class="enhance-card"><span class="enhance-icon">📎</span><span class="enhance-title">Citation Grounding</span>
<div class="enhance-desc">Links every summary sentence back to the most similar source sentence using semantic embeddings. Shows exactly where each claim comes from.</div></div>

<div class="enhance-card"><span class="enhance-icon">🔀</span><span class="enhance-title">Cross-Source Conflicts</span>
<div class="enhance-desc">Compares claims across multiple news sources about the same event. Identifies agreed facts, contradictions, and unique claims.</div></div>

<div class="enhance-card"><span class="enhance-icon">📅</span><span class="enhance-title">Timeline Evolution</span>
<div class="enhance-desc">Tracks how a story evolves over time — detects numerical changes, new entities, and narrative shifts between articles.</div></div>

<div class="enhance-card"><span class="enhance-icon">📊</span><span class="enhance-title">Modern Evaluation</span>
<div class="enhance-desc">ROUGE, BERTScore, SummaC faithfulness metric, and novel n-gram analysis for comprehensive quality measurement.</div></div>

<div class="enhance-card"><span class="enhance-icon">🎯</span><span class="enhance-title">Domain Adaptation</span>
<div class="enhance-desc">Auto-detects article domain (finance, sports, politics, tech, health) and routes to domain-specific processing.</div></div>
        """, unsafe_allow_html=True)

    st.divider()
    st.markdown("#### System")
    st.caption("**Model:** distilbart-cnn-12-6")
    st.caption("**Training:** t5-small + LoRA (3K CNN/DM)")
    st.caption("**Device:** CPU")
    st.caption("**Version:** 2.1.0")


# ── Main Content ──
if mode == "📄 Single Article":
    tab_text, tab_url = st.tabs(["📝 Paste Text", "🔗 From URL"])

    with tab_text:
        article_text = st.text_area(
            "Paste your news article",
            height=220,
            placeholder="Paste a news article here (minimum ~100 words for good results)...",
        )
        analyze_btn = st.button("🔍 Analyze Article", key="analyze_text", type="primary",
                                use_container_width=True)

    with tab_url:
        st.markdown("Enter a news article URL and we'll scrape + summarize it automatically.")
        url = st.text_input("Article URL", placeholder="https://www.bbc.com/news/technology-...")
        url_btn = st.button("🔗 Fetch & Analyze", key="analyze_url", type="primary",
                            use_container_width=True)

    # ── Process text input ──
    if analyze_btn and article_text:
        if len(article_text.split()) < 50:
            st.warning("Article is very short. Results work best with 100+ words.")

        with st.spinner("🧠 Generating summary — first request loads model (~60s), subsequent ~8s..."):
            result = call_api("/summarize", {
                "text": article_text,
                "method": method,
                "max_length": max_length,
                "min_length": min_length,
                "run_audit": run_audit,
                "run_citations": run_citations,
            })

        if result:
            render_full_results(result)

    # ── Process URL input ──
    elif url_btn and url:
        with st.spinner("🌐 Fetching article from URL and analyzing..."):
            result = call_api("/summarize-url", {
                "url": url,
                "method": method,
                "max_length": max_length,
                "min_length": min_length,
                "run_audit": run_audit,
            })
        if result:
            if result.get("title"):
                st.markdown(f"### 📰 {result['title']}")
            render_full_results(result)


elif mode == "🔀 Multi-Source":
    st.markdown("### 🔀 Cross-Source Conflict Detection")
    st.markdown("Paste articles from **different news sources** covering the **same event**. "
                "The system will identify agreed facts, conflicting claims, and unique information.")

    num = st.number_input("Number of sources", 2, 5, 2)
    articles = []
    for i in range(num):
        with st.expander(f"📰 Source {i+1}", expanded=(i < 2)):
            c1, c2 = st.columns([1, 4])
            with c1:
                src = st.text_input("Source", key=f"src_{i}", placeholder="BBC")
            with c2:
                title = st.text_input("Title", key=f"title_{i}", placeholder="Article title")
            txt = st.text_area("Article text", key=f"txt_{i}", height=150,
                               placeholder="Paste article text...")
            if src and txt:
                articles.append({"source": src, "text": txt, "title": title or f"Article from {src}"})

    if st.button("⚔️ Detect Conflicts", type="primary", use_container_width=True) and len(articles) >= 2:
        with st.spinner("🔍 Analyzing cross-source conflicts..."):
            result = call_api("/multi-summarize", {
                "articles": articles,
                "max_length": max_length,
            })

        if result:
            report = result.get("conflict_report", {})

            # Metrics
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("✅ Agreed Facts", len(report.get("agreed_facts", [])))
            with c2:
                st.metric("⚔️ Conflicts", len(report.get("conflicts", [])))
            with c3:
                st.metric("⚠️ Unique Claims", len(report.get("unique_claims", [])))

            st.divider()

            # Individual summaries
            st.markdown("#### 📋 Individual Summaries")
            for item in result.get("individual_summaries", []):
                with st.expander(f"📰 {item['source']}"):
                    st.write(item["summary"])

            # Agreed facts
            if report.get("agreed_facts"):
                st.markdown("#### ✅ Agreed Facts")
                for fact in report["agreed_facts"]:
                    sources = fact.get("sources", [])
                    st.success(f"**{', '.join(sources) if sources else 'Multiple'}**: {fact.get('claim', str(fact))}")

            # Conflicts
            if report.get("conflicts"):
                st.markdown("#### ⚔️ Conflicting Claims")
                for conf in report["conflicts"]:
                    st.error(str(conf))

            # Unique claims
            if report.get("unique_claims"):
                st.markdown("#### ⚠️ Unique Claims (single source)")
                for claim in report["unique_claims"]:
                    st.warning(f"**{claim.get('source', '?')}**: {claim.get('claim', str(claim))}")


elif mode == "📅 Timeline":
    st.markdown("### 📅 Temporal Story Evolution")
    st.markdown("Add articles about the **same topic** at **different dates** to track "
                "how the story evolved — numerical changes, new entities, narrative shifts.")

    num_t = st.number_input("Number of time points", 2, 10, 3)
    timeline_articles = []
    for i in range(num_t):
        with st.expander(f"📅 Time Point {i+1}", expanded=(i < 2)):
            c1, c2, c3 = st.columns([1, 1, 2])
            with c1:
                date = st.date_input("Date", key=f"tdate_{i}")
            with c2:
                src = st.text_input("Source", key=f"tsrc_{i}", placeholder="BBC")
            with c3:
                title = st.text_input("Headline", key=f"ttitle_{i}", placeholder="Article headline")
            txt = st.text_area("Article text", key=f"ttxt_{i}", height=120,
                               placeholder="Paste article text...")
            if txt:
                timeline_articles.append({
                    "text": txt, "title": title or "",
                    "source": src or "unknown",
                    "publish_date": str(date),
                })

    if st.button("📅 Build Timeline", type="primary", use_container_width=True) and len(timeline_articles) >= 2:
        with st.spinner("📅 Building timeline and detecting changes..."):
            result = call_api("/timeline", {"articles": timeline_articles})

        if result and result.get("timeline"):
            # Overview metrics
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("📰 Total Articles", result.get("total_articles", 0))
            with c2:
                st.metric("🔴 Major Developments", result.get("major_developments", 0))
            with c3:
                drift = result.get("overall_semantic_drift", 0)
                st.metric("🌊 Semantic Drift", f"{drift:.2f}")

            st.divider()

            # Timeline events
            for event in result["timeline"]:
                major = "🔴" if event.get("is_major_development") else "⚪"
                st.markdown(f"#### {major} {event.get('date', '')} — {event.get('source', '')}")
                if event.get("title"):
                    st.markdown(f"**{event['title']}**")
                st.markdown(f'<div class="summary-box">{event.get("summary", "")}</div>',
                            unsafe_allow_html=True)

                changes = event.get("changes_from_previous", {})
                if changes:
                    nc = changes.get("numerical_changes", {})
                    if nc.get("new"):
                        st.caption(f"📈 New numbers: {', '.join(str(n) for n in nc['new'])}")
                    if nc.get("removed"):
                        st.caption(f"📉 Removed: {', '.join(str(n) for n in nc['removed'])}")
                    ec = changes.get("entity_changes", {})
                    if ec.get("new"):
                        st.caption(f"🆕 New entities: {', '.join(ec['new'])}")
                    if changes.get("narrative_shifted"):
                        st.caption(f"🔄 Narrative shifted (drift: {changes.get('semantic_drift', 0):.2f})")

                st.divider()
        elif result:
            st.warning("Timeline was empty — make sure articles have enough content.")


# ── Footer ──
st.markdown("""
<div class="footer">
    News Intelligence System v2.0 · Built with T5 + LoRA · 
    Hallucination-Audited · Citation-Grounded · Cross-Source · Temporally-Aware
</div>
""", unsafe_allow_html=True)

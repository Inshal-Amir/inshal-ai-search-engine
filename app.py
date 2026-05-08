import streamlit as st
import time
import json
from collections import Counter
from search_engine.engine import DocumentSearchEngine
from search_engine.preprocessor import DocumentPreprocessor

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Inshal AI Search Engine",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

* { font-family: 'Inter', sans-serif; }

/* Dark background */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    min-height: 100vh;
}
[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.04);
    border-right: 1px solid rgba(255,255,255,0.08);
}
[data-testid="stHeader"] { background: transparent; }

/* Hero banner */
.hero-banner {
    background: linear-gradient(135deg, rgba(99,102,241,0.25), rgba(168,85,247,0.25));
    border: 1px solid rgba(99,102,241,0.4);
    border-radius: 20px;
    padding: 2.5rem 2rem 2rem;
    text-align: center;
    margin-bottom: 2rem;
    backdrop-filter: blur(12px);
}
.hero-title {
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(90deg, #818cf8, #c084fc, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 0.4rem;
}
.hero-sub {
    color: rgba(255,255,255,0.6);
    font-size: 1.05rem;
    margin: 0;
}

/* Result cards */
.result-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 14px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 0.9rem;
    transition: border-color 0.2s;
}
.result-card:hover { border-color: rgba(99,102,241,0.6); }
.result-rank {
    display: inline-block;
    background: linear-gradient(135deg, #6366f1, #a855f7);
    color: #fff;
    font-weight: 700;
    font-size: 0.75rem;
    border-radius: 50%;
    width: 26px; height: 26px;
    line-height: 26px;
    text-align: center;
    margin-right: 8px;
}
.result-text { color: rgba(255,255,255,0.88); font-size: 0.95rem; line-height: 1.55; }
.result-meta { color: rgba(255,255,255,0.45); font-size: 0.78rem; margin-top: 0.5rem; }
.score-pill {
    display: inline-block;
    background: rgba(99,102,241,0.2);
    border: 1px solid rgba(99,102,241,0.4);
    color: #a5b4fc;
    font-size: 0.75rem;
    font-weight: 600;
    border-radius: 20px;
    padding: 2px 10px;
    margin-right: 6px;
}
.algo-badge-tfidf {
    display:inline-block; background:rgba(34,211,238,0.15);
    border:1px solid rgba(34,211,238,0.4); color:#67e8f9;
    font-size:0.72rem; font-weight:600; border-radius:20px; padding:2px 9px;
}
.algo-badge-bm25 {
    display:inline-block; background:rgba(244,114,182,0.15);
    border:1px solid rgba(244,114,182,0.4); color:#f9a8d4;
    font-size:0.72rem; font-weight:600; border-radius:20px; padding:2px 9px;
}

/* Stat boxes */
.stat-box {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 14px;
    padding: 1.1rem;
    text-align: center;
}
.stat-num { font-size: 2rem; font-weight: 800; color: #818cf8; }
.stat-lbl { font-size: 0.78rem; color: rgba(255,255,255,0.5); margin-top: 2px; }

/* Sidebar labels */
[data-testid="stSidebar"] label { color: rgba(255,255,255,0.75) !important; }
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label { color: rgba(255,255,255,0.75) !important; }

/* Search bar */
.stTextInput input {
    background: rgba(255,255,255,0.07) !important;
    border: 1px solid rgba(99,102,241,0.4) !important;
    border-radius: 12px !important;
    color: #fff !important;
    font-size: 1.05rem !important;
    padding: 0.7rem 1rem !important;
}
.stTextInput input:focus { border-color: #818cf8 !important; }

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #6366f1, #a855f7) !important;
    border: none !important;
    border-radius: 10px !important;
    color: #fff !important;
    font-weight: 600 !important;
    padding: 0.55rem 1.6rem !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

/* Section headers */
.section-hdr {
    color: rgba(255,255,255,0.9);
    font-size: 1.1rem;
    font-weight: 700;
    margin: 1.4rem 0 0.8rem;
    display: flex; align-items: center; gap: 8px;
}

/* Hide streamlit branding */
#MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Sample data ────────────────────────────────────────────────────────────────
SAMPLE_DOCS = [
    "Machine learning is a subset of artificial intelligence that focuses on building algorithms.",
    "Deep learning uses neural networks with multiple layers to process complex data.",
    "Natural language processing helps computers understand and generate human language.",
    "Computer vision enables machines to interpret visual information from images and video.",
    "Reinforcement learning teaches agents to make decisions through trial and error rewards.",
    "Data science combines statistics, programming, and domain expertise for insights.",
    "Python is a popular programming language for data analysis, automation, and machine learning.",
    "Neural networks are computational models inspired by the structure of the human brain.",
    "Supervised learning uses labeled training data to build predictive models.",
    "Unsupervised learning discovers hidden patterns in data without pre-labeled examples.",
    "The internet revolutionized global communication and democratized access to information.",
    "Social media platforms connect billions of people across the world in real time.",
    "Cloud computing provides scalable, on-demand computing resources over the internet.",
    "Cybersecurity protects digital systems, networks, and data from malicious attacks.",
    "Blockchain technology enables secure, decentralized, and transparent transactions.",
    "Quantum computing leverages quantum mechanics to solve problems beyond classical limits.",
    "Edge computing processes data closer to the source to reduce latency and bandwidth.",
    "Big data analytics extracts valuable insights from extremely large and complex datasets.",
    "The Internet of Things connects everyday devices to the internet for smarter living.",
    "Augmented reality overlays digital information onto the physical world using devices.",
]

SAMPLE_META = [
    {"category": "AI/ML",       "author": "AI Expert",           "year": 2023},
    {"category": "AI/ML",       "author": "DL Researcher",        "year": 2023},
    {"category": "AI/ML",       "author": "NLP Specialist",       "year": 2022},
    {"category": "AI/ML",       "author": "CV Expert",            "year": 2023},
    {"category": "AI/ML",       "author": "RL Researcher",        "year": 2022},
    {"category": "Data Science","author": "Data Scientist",       "year": 2023},
    {"category": "Programming", "author": "Python Dev",           "year": 2023},
    {"category": "AI/ML",       "author": "Neural Net Expert",    "year": 2022},
    {"category": "AI/ML",       "author": "ML Engineer",          "year": 2023},
    {"category": "AI/ML",       "author": "ML Researcher",        "year": 2022},
    {"category": "Technology",  "author": "Tech Writer",          "year": 2021},
    {"category": "Technology",  "author": "Social Media Expert",  "year": 2023},
    {"category": "Technology",  "author": "Cloud Engineer",       "year": 2023},
    {"category": "Security",    "author": "Security Expert",      "year": 2023},
    {"category": "Technology",  "author": "Blockchain Dev",       "year": 2022},
    {"category": "Technology",  "author": "Quantum Researcher",   "year": 2024},
    {"category": "Technology",  "author": "Edge Computing Dev",   "year": 2023},
    {"category": "Data Science","author": "Big Data Analyst",     "year": 2023},
    {"category": "Technology",  "author": "IoT Engineer",         "year": 2022},
    {"category": "Technology",  "author": "AR Developer",         "year": 2023},
]

# ── Session state ──────────────────────────────────────────────────────────────
if "documents" not in st.session_state:
    st.session_state.documents = SAMPLE_DOCS[:]
    st.session_state.metadata  = SAMPLE_META[:]
if "search_history" not in st.session_state:
    st.session_state.search_history = []
if "last_results" not in st.session_state:
    st.session_state.last_results = {}

# ── Engine builder (cached per doc list) ───────────────────────────────────────
@st.cache_resource(show_spinner=False)
def build_engines(docs_tuple):
    docs = list(docs_tuple)
    meta = st.session_state.metadata
    engines = {}
    for algo in ["tfidf", "bm25"]:
        eng = DocumentSearchEngine(algorithm=algo)
        eng.add_documents(docs, meta[:len(docs)])
        eng.build_index()
        engines[algo] = eng
    return engines

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    algorithm = st.selectbox("Search Algorithm", ["Both (compare)", "TF-IDF only", "BM25 only"])
    top_k      = st.slider("Results per algorithm", 1, 10, 5)
    st.markdown("---")

    # Add custom document
    st.markdown("### 📄 Add Document")
    new_doc  = st.text_area("Document text", height=90, placeholder="Paste any text here…")
    new_cat  = st.text_input("Category",  placeholder="e.g. Technology")
    new_auth = st.text_input("Author",    placeholder="e.g. Jane Doe")
    new_year = st.number_input("Year", min_value=2000, max_value=2030, value=2024)
    if st.button("➕ Add Document"):
        if new_doc.strip():
            st.session_state.documents.append(new_doc.strip())
            st.session_state.metadata.append({"category": new_cat or "General",
                                               "author":   new_auth or "Unknown",
                                               "year":     int(new_year)})
            st.cache_resource.clear()
            st.success("Document added!")
        else:
            st.warning("Please enter document text.")

    st.markdown("---")
    # History
    st.markdown("### 🕓 Recent Searches")
    if st.session_state.search_history:
        for h in reversed(st.session_state.search_history[-8:]):
            st.markdown(f"- `{h}`")
        if st.button("Clear history"):
            st.session_state.search_history = []
    else:
        st.caption("No searches yet.")

    st.markdown("---")
    st.markdown(f"**📚 Corpus size:** {len(st.session_state.documents)} documents")

# ── Hero ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
  <p class="hero-title">🔍 Inshal AI Search Engine</p>
  <p class="hero-sub">NLP-powered document retrieval using TF-IDF &amp; BM25 — built for learning &amp; exploration</p>
</div>
""", unsafe_allow_html=True)

# ── Stats row ──────────────────────────────────────────────────────────────────
ndocs = len(st.session_state.documents)
cats  = set(m.get("category","") for m in st.session_state.metadata[:ndocs])
queries_run = len(st.session_state.search_history)

col1, col2, col3, col4 = st.columns(4)
for c, num, lbl in [
    (col1, ndocs,       "Documents Indexed"),
    (col2, len(cats),   "Categories"),
    (col3, 2,           "Algorithms"),
    (col4, queries_run, "Queries Run"),
]:
    c.markdown(f"""<div class="stat-box">
        <div class="stat-num">{num}</div>
        <div class="stat-lbl">{lbl}</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Search bar ─────────────────────────────────────────────────────────────────
query = st.text_input("", placeholder="🔎  Search documents… e.g. 'neural networks deep learning'", key="query_input", label_visibility="collapsed")

# Quick query chips
st.markdown("<div style='display:flex;gap:8px;flex-wrap:wrap;margin:-8px 0 12px'>", unsafe_allow_html=True)
chips = ["machine learning", "neural networks", "cloud computing", "cybersecurity", "quantum"]
for chip in chips:
    st.markdown(f"<span style='background:rgba(99,102,241,0.2);border:1px solid rgba(99,102,241,0.4);color:#a5b4fc;padding:3px 12px;border-radius:20px;font-size:0.78rem;cursor:pointer'>💡 {chip}</span>", unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)

run_search = st.button("🔍 Search", use_container_width=False)

# ── Run search ─────────────────────────────────────────────────────────────────
if run_search and query.strip():
    q = query.strip()
    if q not in st.session_state.search_history:
        st.session_state.search_history.append(q)

    engines = build_engines(tuple(st.session_state.documents))

    algos_to_run = []
    if algorithm == "Both (compare)":
        algos_to_run = ["tfidf", "bm25"]
    elif algorithm == "TF-IDF only":
        algos_to_run = ["tfidf"]
    else:
        algos_to_run = ["bm25"]

    st.session_state.last_results = {}
    for algo in algos_to_run:
        t0 = time.time()
        results = engines[algo].search(q, top_k=top_k)
        elapsed = time.time() - t0
        st.session_state.last_results[algo] = {"results": results, "time": elapsed}

# ── Display results ────────────────────────────────────────────────────────────
if st.session_state.last_results:
    algos = list(st.session_state.last_results.keys())
    cols  = st.columns(len(algos))

    for col, algo in zip(cols, algos):
        data    = st.session_state.last_results[algo]
        results = data["results"]
        elapsed = data["time"]

        badge = f'<span class="algo-badge-tfidf">TF-IDF</span>' if algo == "tfidf" else f'<span class="algo-badge-bm25">BM25</span>'
        col.markdown(f'<div class="section-hdr">{badge} Results &nbsp;<span style="color:rgba(255,255,255,0.3);font-size:0.78rem;font-weight:400">{elapsed*1000:.1f} ms</span></div>', unsafe_allow_html=True)

        if not results:
            col.info("No matching documents found.")
        else:
            for i, r in enumerate(results, 1):
                doc_text = r["document"]
                score    = r["score"]
                meta     = r.get("metadata", {})
                preview  = doc_text if len(doc_text) <= 120 else doc_text[:117] + "…"

                col.markdown(f"""
<div class="result-card">
  <span class="result-rank">{i}</span>
  <span class="score-pill">Score: {score:.4f}</span>
  <p class="result-text" style="margin-top:0.6rem">{preview}</p>
  <p class="result-meta">
    📂 {meta.get('category','—')} &nbsp;|&nbsp; ✍️ {meta.get('author','—')} &nbsp;|&nbsp; 📅 {meta.get('year','—')}
  </p>
</div>""", unsafe_allow_html=True)

    # ── Score comparison chart ─────────────────────────────────────────────────
    if len(algos) == 2:
        st.markdown('<div class="section-hdr">📊 Score Comparison</div>', unsafe_allow_html=True)
        import pandas as pd

        all_ids = sorted(set(
            r["document_id"] for d in st.session_state.last_results.values() for r in d["results"]
        ))

        chart_data = {}
        for algo in algos:
            score_map = {r["document_id"]: r["score"] for r in st.session_state.last_results[algo]["results"]}
            chart_data[algo.upper()] = [score_map.get(i, 0.0) for i in all_ids]

        df = pd.DataFrame(chart_data, index=[f"Doc {i}" for i in all_ids])
        st.bar_chart(df, color=["#22d3ee", "#f472b6"])

# ── Browse corpus ──────────────────────────────────────────────────────────────
with st.expander("📚 Browse Full Corpus", expanded=False):
    st.markdown(f"**{len(st.session_state.documents)} documents indexed**")
    filter_cat = st.selectbox("Filter by category", ["All"] + sorted(cats), key="cat_filter")

    for i, (doc, meta) in enumerate(zip(st.session_state.documents, st.session_state.metadata)):
        if filter_cat != "All" and meta.get("category") != filter_cat:
            continue
        st.markdown(f"""
<div class="result-card">
  <span class="result-rank">{i}</span>
  <span style="color:rgba(255,255,255,0.85);font-size:0.93rem">{doc}</span>
  <p class="result-meta">📂 {meta.get('category','—')} &nbsp;|&nbsp; ✍️ {meta.get('author','—')} &nbsp;|&nbsp; 📅 {meta.get('year','—')}</p>
</div>""", unsafe_allow_html=True)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;margin-top:3rem;padding-top:1.5rem;
     border-top:1px solid rgba(255,255,255,0.07);color:rgba(255,255,255,0.3);font-size:0.78rem">
  🔍 Inshal AI Search Engine &nbsp;·&nbsp; Powered by TF-IDF &amp; BM25 &nbsp;·&nbsp; Built with Streamlit
</div>
""", unsafe_allow_html=True)

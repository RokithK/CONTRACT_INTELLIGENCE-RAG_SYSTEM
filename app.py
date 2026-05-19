import streamlit as st
st.set_page_config(
    page_title="Contract Intelligence Platform",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

import yaml
import os
import time
from dotenv import load_dotenv

load_dotenv()

from src.retrieval.embedder import Embedder
from src.retrieval.vector_db import VectorDB
from src.retrieval.reranker import Reranker
from src.generation.llm_client import LLMClient
from src.evaluation.metrics import Evaluator
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global font & background ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Hide default Streamlit header ── */
header[data-testid="stHeader"] { background: transparent; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #0f172a 0%, #1e293b 100%);
    border-right: 1px solid #334155;
}
section[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stTextInput label { color: #94a3b8 !important; font-size: 0.8rem !important; }

/* ── Main background ── */
.stApp { background: #0f172a; }
.main .block-container { padding-top: 1.5rem; max-width: 1200px; }

/* ── Hero header ── */
.hero-header {
    background: linear-gradient(135deg, #1e40af 0%, #0f766e 100%);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.8rem;
    box-shadow: 0 8px 32px rgba(0,0,0,0.4);
}
.hero-header h1 { color: #f8fafc; font-size: 2rem; font-weight: 700; margin: 0; letter-spacing: -0.5px; }
.hero-header p  { color: #bfdbfe; font-size: 0.95rem; margin: 0.4rem 0 0; }

/* ── Card containers ── */
.card {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    box-shadow: 0 4px 16px rgba(0,0,0,0.3);
}

/* ── Answer block ── */
.answer-block {
    background: linear-gradient(135deg, #1e3a5f 0%, #1e293b 100%);
    border-left: 4px solid #3b82f6;
    border-radius: 10px;
    padding: 1.4rem 1.6rem;
    color: #e2e8f0;
    font-size: 0.95rem;
    line-height: 1.7;
    white-space: pre-wrap;
}

/* ── Source badge ── */
.source-badge {
    display: inline-block;
    background: #1e3a5f;
    border: 1px solid #3b82f6;
    border-radius: 20px;
    padding: 2px 12px;
    font-size: 0.78rem;
    color: #93c5fd;
    margin-bottom: 0.5rem;
}

/* ── Metric card ── */
.metric-pill {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
}
.metric-pill .val { font-size: 1.8rem; font-weight: 700; color: #38bdf8; }
.metric-pill .lbl { font-size: 0.75rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.08em; }

/* ── Input & button overrides ── */
.stTextInput input {
    background: #1e293b !important;
    border: 1px solid #334155 !important;
    border-radius: 10px !important;
    color: #f1f5f9 !important;
    font-size: 0.95rem !important;
    padding: 0.7rem 1rem !important;
}
.stTextInput input:focus {
    border-color: #3b82f6 !important;
    box-shadow: 0 0 0 3px rgba(59,130,246,0.2) !important;
}
.stButton > button {
    background: linear-gradient(135deg, #1d4ed8, #0891b2) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.6rem 2rem !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    transition: opacity 0.2s ease !important;
    width: 100%;
}
.stButton > button:hover { opacity: 0.88 !important; }

/* ── Tab styling ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
    background: #1e293b;
    border-radius: 12px;
    padding: 6px;
    border: 1px solid #334155;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px !important;
    color: #94a3b8 !important;
    font-weight: 500 !important;
    padding: 0.45rem 1.2rem !important;
}
.stTabs [aria-selected="true"] {
    background: #1d4ed8 !important;
    color: white !important;
}

/* ── Expander ── */
.streamlit-expanderHeader {
    background: #1e293b !important;
    border: 1px solid #334155 !important;
    border-radius: 10px !important;
    color: #e2e8f0 !important;
}
.streamlit-expanderContent {
    background: #0f172a !important;
    border: 1px solid #334155 !important;
    border-top: none !important;
}

/* ── Divider ── */
hr { border-color: #334155 !important; }

/* ── Info / warning / error boxes ── */
.stAlert { border-radius: 10px !important; }

/* ── Progress bar ── */
.stProgress > div > div { background: linear-gradient(90deg, #1d4ed8, #0891b2) !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# CONFIG & INITIALIZATION
# ─────────────────────────────────────────────
@st.cache_resource
def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

config = load_config()

@st.cache_resource
def load_components():
    logger.info("Initializing components for Streamlit app...")
    embedder = Embedder(model_name=config['embeddings']['model_name'], device=config['embeddings']['device'])
    vector_db = VectorDB(index_path=config['paths']['faiss_index'], metadata_path=config['paths']['metadata_store'])
    reranker  = Reranker(model_name=config['reranking']['model_name'], device=config['embeddings']['device'])
    return embedder, vector_db, reranker

embedder, vector_db, reranker = load_components()

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚖️ Contract Intelligence")
    st.markdown("<hr/>", unsafe_allow_html=True)

    st.markdown("### 🤖 LLM Settings")
    providers     = ["groq", "ollama"]
    default_idx   = providers.index(config['llm']['provider']) if config['llm']['provider'] in providers else 0
    llm_provider  = st.selectbox("Provider", providers, index=default_idx)

    groq_models   = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "mixtral-8x7b-32768", "gemma2-9b-it"]
    if llm_provider == "groq":
        llm_model = st.selectbox("Model", groq_models,
                                  index=groq_models.index(config['llm']['model_name'])
                                  if config['llm']['model_name'] in groq_models else 0)
    else:
        llm_model = st.text_input("Ollama Model Name", value="llama3")

    st.markdown("<hr/>", unsafe_allow_html=True)
    st.markdown("### 🔍 Retrieval Settings")
    top_k_initial  = st.slider("Initial Retrieval (Top-N)", min_value=5, max_value=50,
                                value=config['reranking']['top_n_initial'], step=5)
    top_k_reranked = st.slider("Reranked Results (Top-K)", min_value=1, max_value=10,
                                value=config['reranking']['top_n_reranked'])

    st.markdown("<hr/>", unsafe_allow_html=True)
    st.markdown("### 📊 Evaluation Settings")
    run_faithfulness = st.toggle("Run Faithfulness Check (LLM-as-Judge)", value=False,
                                  help="Uses LLM to judge if the answer is grounded. Adds latency.")
    top_k_eval = st.selectbox("Eval K (Precision/Recall@K)", [1, 3, 5, 10], index=1)

    st.markdown("<hr/>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:0.75rem; color:#475569; text-align:center;'>
    Contract Intelligence Platform<br/>Powered by FAISS · Groq · Sentence-Transformers
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# LLM CLIENT (respects sidebar changes)
# ─────────────────────────────────────────────
if "llm_client" not in st.session_state or \
   st.session_state.get("llm_provider") != llm_provider or \
   st.session_state.get("llm_model") != llm_model:
    st.session_state.llm_client   = LLMClient(provider=llm_provider, model_name=llm_model,
                                               temperature=config['llm']['temperature'])
    st.session_state.llm_provider = llm_provider
    st.session_state.llm_model    = llm_model

llm_client = st.session_state.llm_client

# ─────────────────────────────────────────────
# HERO HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
    <h1>⚖️ Contract Intelligence Platform</h1>
    <p>Semantic search, clause extraction & grounded Q&amp;A across 500+ legal contracts · Powered by RAG</p>
</div>
""", unsafe_allow_html=True)

# Vector DB status badge
total_docs = vector_db.index.ntotal
if total_docs > 0:
    st.success(f"✅ Vector store loaded — **{total_docs:,} chunks** from **500 contracts** indexed and ready.")
else:
    st.error("❌ Vector Database is empty. Run `python build_index.py` first.")

st.markdown("")

# ─────────────────────────────────────────────
# QUERY INPUT
# ─────────────────────────────────────────────
col_q, col_btn = st.columns([5, 1])
with col_q:
    query = st.text_input(
        label="query",
        label_visibility="collapsed",
        placeholder="e.g.  Which confidentiality obligations are imposed on the consultant in contract_064?",
    )
with col_btn:
    search_clicked = st.button("🔍 Search", use_container_width=True)

# ─────────────────────────────────────────────
# RESULTS
# ─────────────────────────────────────────────
if search_clicked:
    if not query.strip():
        st.warning("Please enter a question or search term.")
    else:
        with st.spinner("Retrieving, reranking and generating answer…"):
            t0 = time.time()

            # 1. Embed
            query_emb = embedder.embed_query(query)
            t_embed   = time.time() - t0

            # 2. Dense retrieval
            retrieved_docs = vector_db.search(query_emb, top_k=top_k_initial)
            t_retrieve     = time.time() - t0 - t_embed

            if not retrieved_docs:
                st.error("No documents found. Ensure the vector store is populated.")
                st.stop()

            # 3. Rerank
            reranked_docs = reranker.rerank(query, retrieved_docs, top_n=top_k_reranked)
            t_rerank      = time.time() - t0 - t_embed - t_retrieve

            # 4. Generate
            answer        = llm_client.generate_answer(query, reranked_docs)
            t_generate    = time.time() - t0 - t_embed - t_retrieve - t_rerank
            t_total       = time.time() - t0

        # ── Build context string for evaluation ──
        context_str = "\n\n".join(doc.get("text", "") for doc in reranked_docs)

        # ── Faithfulness check (optional) ──
        faithfulness_result = None
        if run_faithfulness:
            evaluator = Evaluator(llm_client)
            with st.spinner("Running faithfulness check…"):
                faithfulness_result = evaluator.evaluate_faithfulness(query, context_str, answer)

        # ── Precision & Recall (based on unique doc IDs in reranked results) ──
        retrieved_doc_ids  = list(dict.fromkeys(doc.get("doc_id", "") for doc in retrieved_docs))
        reranked_doc_ids   = list(dict.fromkeys(doc.get("doc_id", "") for doc in reranked_docs))

        # ─────────────────────────────────────────
        # TABS
        # ─────────────────────────────────────────
        tab_answer, tab_sources, tab_eval = st.tabs([
            "💬 Answer", "📄 Sources", "📊 Evaluation Metrics"
        ])

        # ── TAB 1: Answer ──
        with tab_answer:
            st.markdown(f"""
            <div class="card">
                <div style="font-size:0.78rem; color:#94a3b8; margin-bottom:0.6rem;">
                    🤖 Generated by <strong>{llm_model}</strong> via <strong>{llm_provider.upper()}</strong>
                    &nbsp;|&nbsp; ⏱ {t_total:.2f}s total
                </div>
                <div class="answer-block">{answer}</div>
            </div>
            """, unsafe_allow_html=True)

        # ── TAB 2: Sources ──
        with tab_sources:
            st.markdown(f"**Top {len(reranked_docs)} reranked sources** used to generate the answer:")
            for i, doc in enumerate(reranked_docs):
                title  = doc.get("title", doc.get("doc_id", "Unknown Document"))
                score  = doc.get("rerank_score", 0.0)
                text   = doc.get("text", "")
                with st.expander(f"Source {i+1} — {title}  (score: {score:.4f})"):
                    st.markdown(f'<span class="source-badge">📄 {title}</span>', unsafe_allow_html=True)
                    st.markdown(f"**Cross-Encoder Relevance Score:** `{score:.4f}`")
                    st.divider()
                    st.markdown(text)

        # ── TAB 3: Evaluation Metrics ──
        with tab_eval:
            st.markdown("### 📊 Live Evaluation Metrics")
            st.caption("Metrics computed for this query. Retrieval metrics use unique document IDs as proxies.")
            st.markdown("")

            # ── Latency breakdown ──
            st.markdown("#### ⏱ Latency Breakdown")
            c1, c2, c3, c4, c5 = st.columns(5)
            with c1:
                st.metric("Total Latency", f"{t_total:.2f}s")
            with c2:
                st.metric("Embedding", f"{t_embed:.2f}s")
            with c3:
                st.metric("Retrieval", f"{t_retrieve:.2f}s")
            with c4:
                st.metric("Reranking", f"{t_rerank:.2f}s")
            with c5:
                st.metric("Generation", f"{t_generate:.2f}s")

            st.markdown("---")

            # ── Retrieval metrics ──
            st.markdown("#### 🔍 Retrieval Metrics")
            st.caption(f"Computed against the top-{top_k_eval} reranked results vs. all initially retrieved docs.")

            # Unique doc IDs from initial retrieval vs reranked (overlap measure)
            overlap_k = len(set(reranked_doc_ids[:top_k_eval]).intersection(set(retrieved_doc_ids[:top_k_eval])))
            precision_k = overlap_k / top_k_eval if top_k_eval > 0 else 0.0
            recall_k    = overlap_k / len(retrieved_doc_ids) if retrieved_doc_ids else 0.0

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.metric(f"Precision@{top_k_eval}",
                          f"{precision_k:.2%}",
                          help="Proportion of reranked top-K docs that were in the initial retrieval pool.")
            with m2:
                st.metric(f"Recall@{top_k_eval}",
                          f"{recall_k:.2%}",
                          help="Proportion of the initial pool covered by the reranked top-K.")
            with m3:
                st.metric("Docs Retrieved (Dense)", len(retrieved_docs))
            with m4:
                st.metric("Docs After Reranking",  len(reranked_docs))

            # Reranker score distribution
            st.markdown("")
            st.markdown("**Cross-Encoder Score Distribution (Reranked Docs)**")
            score_data = {doc.get("doc_id", f"doc_{i}"): round(doc.get("rerank_score", 0), 4)
                          for i, doc in enumerate(reranked_docs)}
            st.bar_chart(score_data)

            st.markdown("---")

            # ── Faithfulness ──
            st.markdown("#### 🧠 Faithfulness (LLM-as-Judge)")
            if run_faithfulness and faithfulness_result is not None:
                if faithfulness_result:
                    st.success("✅ **Faithful** — The answer is fully grounded in the retrieved contract context.")
                else:
                    st.error("⚠️ **Not Faithful** — The answer may contain information not found in the context (potential hallucination).")

                citation_score = sum(
                    1 for doc in reranked_docs if doc.get("doc_id", "") and doc.get("doc_id", "") in answer
                )
                st.metric("Citation Match", f"{citation_score}/{len(reranked_docs)}",
                          help="Number of source document IDs explicitly mentioned in the answer.")
            else:
                st.info("Enable **Faithfulness Check** in the sidebar to run LLM-as-Judge evaluation for this query.")

            st.markdown("---")

            # ── Groundedness summary card ──
            st.markdown("#### 📋 Query Summary")
            st.markdown(f"""
            <div class="card" style="font-size:0.85rem; color:#cbd5e1; line-height:1.9;">
                <b>Query:</b> {query}<br/>
                <b>Provider:</b> {llm_provider.upper()} &nbsp;|&nbsp; <b>Model:</b> {llm_model}<br/>
                <b>Chunks Retrieved (Dense):</b> {len(retrieved_docs)}&nbsp;|&nbsp;
                <b>After Reranking:</b> {len(reranked_docs)}<br/>
                <b>Total Latency:</b> {t_total:.2f}s
            </div>
            """, unsafe_allow_html=True)

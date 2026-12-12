import os
import streamlit as st
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, CrossEncoder
from qdrant_client import QdrantClient
from groq import Groq

load_dotenv()

COLLECTION_NAME = "strivers_a2z"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GROQ_MODEL = "openai/gpt-oss-120b"

st.set_page_config(
    page_title="Project Strivers — A2Z DSA Revision",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- Clean Modern Dark UI Styling ---
st.markdown("""
<style>
    /* Hide default Streamlit clutter */
    #MainMenu, footer, header {visibility: hidden;}
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1280px;
    }

    /* Hero Header */
    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin-bottom: 0.25rem;
        background: linear-gradient(90deg, #ffffff 0%, #94a3b8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-sub {
        color: #94a3b8;
        font-size: 0.98rem;
        margin-bottom: 1.5rem;
    }

    /* Clean Answer & Source Cards */
    .answer-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 14px;
        padding: 1.4rem 1.6rem;
        margin-bottom: 1.2rem;
        line-height: 1.65;
    }
    .section-label {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #60a5fa;
        margin-bottom: 0.6rem;
    }
    .source-card {
        background: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
    }
    .source-card-active {
        background: #172554;
        border: 1px solid #3b82f6;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
    }
    .source-title {
        font-size: 0.92rem;
        font-weight: 600;
        color: #f1f5f9;
        margin-bottom: 0.15rem;
    }
    .source-meta {
        font-size: 0.8rem;
        color: #94a3b8;
    }
    .source-meta a {
        color: #60a5fa;
        text-decoration: none;
    }
    .player-meta {
        font-size: 0.88rem;
        color: #cbd5e1;
        margin-bottom: 0.75rem;
    }
    iframe {
        border-radius: 12px;
        border: 1px solid #1f2937;
    }
</style>
""", unsafe_allow_html=True)

def get_secret(key):
    """Reads from Streamlit Cloud secrets first, then local .env."""
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return os.getenv(key)

@st.cache_resource
def load_resources():
    embedder = SentenceTransformer(EMBED_MODEL)
    reranker = CrossEncoder(RERANK_MODEL)

    qdrant_url = get_secret("QDRANT_URL")
    qdrant_key = get_secret("QDRANT_API_KEY")
    if qdrant_url and qdrant_key:
        qdrant = QdrantClient(url=qdrant_url, api_key=qdrant_key, timeout=30)
    else:
        qdrant = QdrantClient(path="qdrant_db")

    groq_client = Groq(api_key=get_secret("GROQ_API_KEY"))
    return embedder, reranker, qdrant, groq_client

def format_time(seconds):
    mins, secs = divmod(int(seconds), 60)
    return f"{mins}:{secs:02d}"

def normalize_query(query, groq_client):
    res = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{
            "role": "user",
            "content": (
                "Fix spelling mistakes and expand abbreviations (like dp -> dynamic programming) "
                "in this search query. If it is in Hinglish, translate it to a short English DSA "
                "search query. Return ONLY the cleaned query, nothing else.\n\n"
                f"Query: {query}"
            ),
        }],
        temperature=0.0,
    )
    return res.choices[0].message.content.strip()

def search_and_answer(query, embedder, reranker, qdrant, groq_client):
    clean_query = normalize_query(query, groq_client)
    query_text = f"Represent this sentence for searching relevant passages: {clean_query}"
    query_vec = embedder.encode(query_text, normalize_embeddings=True).tolist()

    candidates = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vec,
        limit=20,
    ).points

    if not candidates:
        return "No such info in playlist.", []

    pairs = [[clean_query, f"{c.payload['topic']}. {c.payload['text']}"] for c in candidates]
    rerank_scores = reranker.predict(pairs)
    ranked = sorted(zip(candidates, rerank_scores), key=lambda x: x[1], reverse=True)

    if ranked[0][1] < -2.0:
        return "No such info in playlist.", []

    top_5 = ranked[:5]
    context_blocks = []
    sources = []

    for i, (hit, score) in enumerate(top_5, start=1):
        p = hit.payload
        context_blocks.append(
            f"[{i}] Title: {p['title']} (at {format_time(p['start'])})\n"
            f"Transcript: {p['text']}"
        )
        sources.append({
            "rank": i,
            "video_id": p["video_id"],
            "title": p["title"],
            "start": int(p["start"]),
            "time_str": format_time(p["start"]),
            "url": p["timestamp_url"],
            "score": float(score),
        })

    context_text = "\n\n".join(context_blocks)
    prompt = f"""You are a helpful DSA revision assistant for Striver's A2Z DSA playlist.
Use the 5 lecture excerpts below to answer the student's question.

Language Rule (IMPORTANT):
- Match the language of the Student Question automatically:
  - If the question is in English, answer in clear, simple English.
  - If the question is in Hinglish or Hindi (e.g., "kya hai", "kaise kare"), answer in clear, simple Hinglish (Hindi written in English letters).

Content Rules:
- Base your answer strictly on the provided lecture excerpts and cite them inline like [1], [2].
- Summarize what Striver explains (logic, approach, or code flow) in short, easy-to-revise points.
- Do NOT use HTML tags like <br>. Use standard Markdown bullet points instead of tables.
- ONLY reply "No such info in playlist." if the question is completely unrelated to DSA or completely absent from all 5 excerpts.

Lecture Excerpts:
{context_text}

Student Question: {query}
"""

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return response.choices[0].message.content, sources

# --- Session State ---
for key, default in [("answer", None), ("sources", []), ("active_idx", 0), ("query_input", "")]:
    if key not in st.session_state:
        st.session_state[key] = default

# --- Header ---
st.markdown('<div class="hero-title">🎯 Project Strivers</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Instant A2Z DSA revision across 315 lectures — ask in English or Hinglish and jump to the exact second.</div>',
    unsafe_allow_html=True,
)

with st.spinner("Loading AI search engine..."):
    embedder, reranker, qdrant, groq_client = load_resources()

# --- Search Bar ---
with st.form("search_form", border=False):
    col_in, col_btn = st.columns([5, 1])
    with col_in:
        query = st.text_input(
            "Ask your DSA doubt",
            value=st.session_state.query_input,
            placeholder="Ask a doubt (e.g., Kadane's algorithm, or linked list me loop kaise detect kare?)",
            label_visibility="collapsed",
        )
    with col_btn:
        submitted = st.form_submit_button("Search", type="primary", use_container_width=True)

# --- Quick Example Chips (shown before first search) ---
if not st.session_state.answer:
    st.caption("Try a quick revision query:")
    examples = [
        "Explain Kadane's algorithm",
        "Serialize and deserialize a binary tree",
        "linked list me loop kaise detect kare",
        "Memoization vs Tabulation in DP",
    ]
    chip_cols = st.columns(len(examples))
    for col, ex in zip(chip_cols, examples):
        if col.button(ex, use_container_width=True):
            st.session_state.query_input = ex
            query = ex
            submitted = True

if submitted and query.strip():
    st.session_state.query_input = query.strip()
    with st.spinner("Searching 315 lectures..."):
        answer, sources = search_and_answer(query.strip(), embedder, reranker, qdrant, groq_client)
        st.session_state.answer = answer
        st.session_state.sources = sources
        st.session_state.active_idx = 0

# --- Results Layout ---
if st.session_state.answer:
    st.markdown("<br>", unsafe_allow_html=True)
    left_col, right_col = st.columns([1.15, 1], gap="large")

    with left_col:
        st.markdown('<div class="section-label">Revision Summary</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="answer-card">\n\n{st.session_state.answer}\n\n</div>', unsafe_allow_html=True)

        if st.session_state.sources:
            st.markdown('<div class="section-label">Top 5 Matching Lectures</div>', unsafe_allow_html=True)
            for idx, src in enumerate(st.session_state.sources):
                is_active = idx == st.session_state.active_idx
                card_cls = "source-card-active" if is_active else "source-card"

                c1, c2 = st.columns([4.2, 1.2], vertical_alignment="center")
                with c1:
                    st.markdown(
                        f'<div class="{card_cls}">'
                        f'<div class="source-title">[{src["rank"]}] {src["title"]}</div>'
                        f'<div class="source-meta">Starts at <b>{src["time_str"]}</b> • '
                        f'<a href="{src["url"]}" target="_blank">Open in YouTube ↗</a></div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                with c2:
                    btn_label = "Playing" if is_active else f"▶ {src['time_str']}"
                    if st.button(btn_label, key=f"play_{idx}", use_container_width=True, disabled=is_active):
                        st.session_state.active_idx = idx
                        st.rerun()

    with right_col:
        if st.session_state.sources:
            active = st.session_state.sources[st.session_state.active_idx]
            st.markdown(f'<div class="section-label">Now Playing — Source [{active["rank"]}]</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="player-meta"><b>{active["title"]}</b> • starting at <code>{active["time_str"]}</code></div>',
                unsafe_allow_html=True,
            )
            embed_url = f"https://www.youtube.com/embed/{active['video_id']}?start={active['start']}&autoplay=1"
            st.components.v1.iframe(embed_url, height=390)
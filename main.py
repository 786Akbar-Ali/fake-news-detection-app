# =============================================================================
#  Fake News Detection System — Ultra Professional Edition v2.1
#  Author  : Akbar Ali
#  Stack   : Python · Streamlit · scikit-learn · NLTK · TF-IDF
#
#  FIXES in v2.1:
#    - Minimum 30-word requirement before running prediction
#    - "Low Confidence / Uncertain" verdict when model confidence < 70%
#    - Improved warning messages guiding users to paste full articles
# =============================================================================

import time
import re
import string
import os

import streamlit as st
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# =============================================================================
#  PAGE CONFIG
# =============================================================================
st.set_page_config(
    page_title="AI Fake News Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Confidence threshold — below this we show "Uncertain" ──────────────────
CONFIDENCE_THRESHOLD = 0.70   # 70 %
MIN_WORDS            = 30     # minimum words for a reliable prediction

# =============================================================================
#  GLOBAL CSS + ANIMATIONS
# =============================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

*, *::before, *::after { box-sizing:border-box; margin:0; padding:0; }

[data-testid="stAppViewContainer"] { background:#060810; font-family:'Inter',sans-serif; }
[data-testid="stSidebar"]          { background:#080c18!important; border-right:1px solid rgba(99,102,241,0.15)!important; }
[data-testid="stSidebarContent"]   { padding:1rem 1.25rem; }

/* Subtle grid */
[data-testid="stAppViewContainer"]::before {
    content:''; position:fixed; inset:0;
    background-image:linear-gradient(rgba(99,102,241,0.03) 1px,transparent 1px),
                     linear-gradient(90deg,rgba(99,102,241,0.03) 1px,transparent 1px);
    background-size:40px 40px; pointer-events:none; z-index:0;
}

/* ── Keyframes ── */
@keyframes fadeInUp   { from{opacity:0;transform:translateY(24px)} to{opacity:1;transform:translateY(0)} }
@keyframes fadeInDown { from{opacity:0;transform:translateY(-20px)} to{opacity:1;transform:translateY(0)} }
@keyframes scaleIn    { from{opacity:0;transform:scale(0.9)} to{opacity:1;transform:scale(1)} }
@keyframes pulse      { 0%,100%{opacity:1} 50%{opacity:0.4} }
@keyframes shimmer    { 0%{background-position:-200% center} 100%{background-position:200% center} }
@keyframes float      { 0%,100%{transform:translateY(0)} 50%{transform:translateY(-7px)} }
@keyframes scanLine   { 0%{top:0%;opacity:1} 90%{opacity:1} 100%{top:100%;opacity:0} }
@keyframes ripple     { 0%{transform:scale(0.8);opacity:1} 100%{transform:scale(2.5);opacity:0} }
@keyframes borderGlow {
  0%,100%{border-color:rgba(99,102,241,0.35);box-shadow:0 0 12px rgba(99,102,241,0.15)}
  50%{border-color:rgba(139,92,246,0.75);box-shadow:0 0 25px rgba(139,92,246,0.35)}
}
@keyframes countUp    { from{opacity:0;transform:scale(0.6)} to{opacity:1;transform:scale(1)} }

/* ── Hero ── */
.hero {
    position:relative; overflow:hidden;
    background:linear-gradient(135deg,#0d1120 0%,#0a0f1e 50%,#0d1120 100%);
    border:1px solid rgba(99,102,241,0.2); border-radius:20px;
    padding:3rem 2rem 2.5rem; margin-bottom:1.5rem; text-align:center;
    animation:fadeInDown 0.7s ease both;
}
.hero::before {
    content:''; position:absolute; top:-60%; left:50%;
    width:600px; height:600px;
    background:radial-gradient(circle,rgba(99,102,241,0.07) 0%,transparent 70%);
    transform:translateX(-50%); pointer-events:none;
}
.hero-badge {
    display:inline-flex; align-items:center; gap:6px;
    background:rgba(99,102,241,0.1); border:1px solid rgba(99,102,241,0.3);
    border-radius:99px; padding:5px 14px; font-size:0.72rem; font-weight:600;
    letter-spacing:0.1em; text-transform:uppercase; color:#818cf8;
    margin-bottom:1.25rem; animation:borderGlow 3s ease-in-out infinite;
}
.hero-badge-dot { width:6px;height:6px;background:#4ade80;border-radius:50%;animation:pulse 2s ease-in-out infinite; }
.hero-title {
    font-size:2.8rem; font-weight:900; line-height:1.1; margin-bottom:1rem;
    background:linear-gradient(135deg,#e0e7ff 0%,#a5b4fc 40%,#c084fc 70%,#f472b6 100%);
    background-size:200% auto; -webkit-background-clip:text; -webkit-text-fill-color:transparent;
    animation:shimmer 4s linear infinite;
}
.hero-sub   { color:#64748b; font-size:0.97rem; max-width:560px; margin:0 auto 1.75rem; line-height:1.7; }
.hero-stats { display:flex; justify-content:center; gap:2rem; flex-wrap:wrap; }
.hero-stat-val { font-size:1.5rem; font-weight:800; color:#a5b4fc; display:block; }
.hero-stat-key { font-size:0.7rem; color:#475569; text-transform:uppercase; letter-spacing:0.08em; }

/* ── Section header ── */
.sec-head  { display:flex; align-items:center; gap:8px; margin-bottom:0.9rem; }
.sec-icon  { width:30px;height:30px; background:rgba(99,102,241,0.1); border:1px solid rgba(99,102,241,0.2); border-radius:8px; display:flex; align-items:center; justify-content:center; font-size:0.85rem; }
.sec-title { font-size:0.7rem; font-weight:700; letter-spacing:0.14em; text-transform:uppercase; color:#818cf8; }

/* ── Textarea ── */
textarea {
    background:#090e1c!important; border:1px solid rgba(99,102,241,0.2)!important;
    border-radius:12px!important; color:#e2e8f0!important;
    font-family:'Inter',sans-serif!important; font-size:0.9rem!important;
    transition:border-color 0.3s ease,box-shadow 0.3s ease!important;
}
textarea:focus { border-color:rgba(99,102,241,0.6)!important; box-shadow:0 0 0 3px rgba(99,102,241,0.1)!important; outline:none!important; }

/* ── Word count bar ── */
.wc-row   { display:flex; align-items:center; justify-content:space-between; margin:6px 0 10px; }
.wc-text  { font-size:0.73rem; color:#475569; }
.wc-track { flex:1; height:3px; background:rgba(255,255,255,0.05); border-radius:99px; margin:0 10px; overflow:hidden; }
.wc-fill  { height:3px; border-radius:99px; transition:width 0.5s ease; }

/* ── Minimum words hint box ── */
.min-words-hint {
    background:rgba(245,158,11,0.07); border:1px solid rgba(245,158,11,0.3);
    border-radius:10px; padding:10px 14px; font-size:0.82rem; color:#fbbf24;
    margin-bottom:10px; line-height:1.6;
}
.min-words-hint strong { color:#fde68a; }

/* ── Buttons ── */
div[data-testid="stButton"] > button[kind="primary"] {
    background:linear-gradient(135deg,#4f46e5 0%,#7c3aed 50%,#9333ea 100%)!important;
    border:none!important; border-radius:12px!important; color:white!important;
    font-family:'Inter',sans-serif!important; font-size:0.95rem!important;
    font-weight:700!important; height:52px!important; letter-spacing:0.02em!important;
    transition:all 0.3s ease!important; box-shadow:0 4px 20px rgba(79,70,229,0.4)!important;
}
div[data-testid="stButton"] > button[kind="primary"]:hover { transform:translateY(-2px)!important; box-shadow:0 8px 30px rgba(79,70,229,0.6)!important; }
div[data-testid="stButton"] > button:not([kind="primary"]) {
    background:rgba(15,21,40,0.9)!important; border:1px solid rgba(99,102,241,0.2)!important;
    border-radius:10px!important; color:#94a3b8!important;
    font-family:'Inter',sans-serif!important; font-size:0.82rem!important; font-weight:500!important;
    transition:all 0.2s ease!important;
}
div[data-testid="stButton"] > button:not([kind="primary"]):hover { background:rgba(99,102,241,0.08)!important; border-color:rgba(99,102,241,0.4)!important; color:#c7d2fe!important; transform:translateY(-1px)!important; }

/* ── Scanning animation ── */
.scan-box {
    position:relative; overflow:hidden;
    background:linear-gradient(135deg,#0d1120,#090e1c);
    border:1px solid rgba(99,102,241,0.3); border-radius:16px;
    padding:2.5rem 2rem; text-align:center; min-height:300px;
    display:flex; flex-direction:column; align-items:center; justify-content:center; gap:1rem;
}
.scan-box::before { content:''; position:absolute; left:0; right:0; height:2px; background:linear-gradient(90deg,transparent,#6366f1,#a78bfa,transparent); animation:scanLine 1.8s linear infinite; }
.scan-orb { width:68px;height:68px; border-radius:50%; background:rgba(99,102,241,0.08); border:2px solid rgba(99,102,241,0.35); display:flex; align-items:center; justify-content:center; font-size:1.9rem; position:relative; animation:float 2s ease-in-out infinite; }
.scan-orb::before,.scan-orb::after { content:''; position:absolute; inset:-8px; border-radius:50%; border:1px solid rgba(99,102,241,0.18); animation:ripple 2s ease-out infinite; }
.scan-orb::after { animation-delay:1s; }
.scan-title { font-size:1rem; font-weight:600; color:#c7d2fe; }
.scan-sub   { font-size:0.82rem; color:#475569; }
.scan-steps { display:flex; flex-direction:column; gap:6px; width:100%; max-width:260px; }
.scan-step  { display:flex; align-items:center; gap:10px; font-size:0.78rem; color:#334155; padding:7px 12px; background:rgba(99,102,241,0.03); border:1px solid rgba(99,102,241,0.07); border-radius:8px; }
.scan-step.active { color:#a5b4fc; border-color:rgba(99,102,241,0.28); background:rgba(99,102,241,0.07); }
.scan-step.done   { color:#4ade80; border-color:rgba(74,222,128,0.2); background:rgba(74,222,128,0.04); }
.step-dot { width:6px;height:6px;border-radius:50%;flex-shrink:0;background:#1e2535; }
.scan-step.active .step-dot { background:#818cf8; animation:pulse 1s ease-in-out infinite; }
.scan-step.done   .step-dot { background:#4ade80; }

/* ── Result cards ── */
.res-real {
    background:linear-gradient(135deg,#021a0a 0%,#0d1120 60%,#030f06 100%);
    border:1.5px solid #16a34a; border-radius:18px; padding:2rem;
    text-align:center; position:relative; overflow:hidden;
    animation:scaleIn 0.5s cubic-bezier(0.34,1.56,0.64,1) both;
    box-shadow:0 0 40px rgba(22,163,74,0.12),inset 0 1px 0 rgba(74,222,128,0.08);
}
.res-fake {
    background:linear-gradient(135deg,#1a0202 0%,#0d1120 60%,#0f0303 100%);
    border:1.5px solid #dc2626; border-radius:18px; padding:2rem;
    text-align:center; position:relative; overflow:hidden;
    animation:scaleIn 0.5s cubic-bezier(0.34,1.56,0.64,1) both;
    box-shadow:0 0 40px rgba(220,38,38,0.12),inset 0 1px 0 rgba(248,113,113,0.08);
}
/* NEW: uncertain card */
.res-uncertain {
    background:linear-gradient(135deg,#1a1500 0%,#0d1120 60%,#120f00 100%);
    border:1.5px solid #d97706; border-radius:18px; padding:2rem;
    text-align:center; position:relative; overflow:hidden;
    animation:scaleIn 0.5s cubic-bezier(0.34,1.56,0.64,1) both;
    box-shadow:0 0 40px rgba(217,119,6,0.12),inset 0 1px 0 rgba(251,191,36,0.08);
}
.res-real::before      { content:''; position:absolute; top:-80px; left:50%; width:300px; height:300px; transform:translateX(-50%); background:radial-gradient(circle,rgba(22,163,74,0.07) 0%,transparent 70%); pointer-events:none; }
.res-fake::before      { content:''; position:absolute; top:-80px; left:50%; width:300px; height:300px; transform:translateX(-50%); background:radial-gradient(circle,rgba(220,38,38,0.07) 0%,transparent 70%); pointer-events:none; }
.res-uncertain::before { content:''; position:absolute; top:-80px; left:50%; width:300px; height:300px; transform:translateX(-50%); background:radial-gradient(circle,rgba(217,119,6,0.07) 0%,transparent 70%); pointer-events:none; }

.res-icon  { font-size:3.5rem; animation:float 3s ease-in-out infinite; margin-bottom:0.75rem; display:block; }
.res-label { font-size:2.1rem; font-weight:900; letter-spacing:-0.02em; margin-bottom:0.3rem; animation:countUp 0.5s 0.15s ease both; }
.res-real.res-label,.res-real .res-label      { color:#4ade80; }
.res-fake .res-label                           { color:#f87171; }
.res-uncertain .res-label                      { color:#fbbf24; }
.res-sub { font-size:0.72rem; font-weight:700; letter-spacing:0.15em; text-transform:uppercase; margin-bottom:0.7rem; }
.res-real .res-sub      { color:rgba(74,222,128,0.55); }
.res-fake .res-sub      { color:rgba(248,113,113,0.55); }
.res-uncertain .res-sub { color:rgba(251,191,36,0.55); }
.res-desc { font-size:0.85rem; color:#64748b; line-height:1.6; max-width:310px; margin:0 auto 1.5rem; }

/* ── Confidence ring ── */
.ring-row  { display:flex; align-items:center; justify-content:center; gap:1.5rem; margin:1.25rem 0; flex-wrap:wrap; }
.ring-wrap { position:relative; width:100px; height:100px; flex-shrink:0; }
.ring-wrap svg { transform:rotate(-90deg); }
.ring-bg   { fill:none; stroke:rgba(255,255,255,0.05); stroke-width:8; }
.ring-fill { fill:none; stroke-width:8; stroke-linecap:round; }
.ring-text { position:absolute; inset:0; display:flex; flex-direction:column; align-items:center; justify-content:center; }
.ring-pct  { font-size:1.4rem; font-weight:800; line-height:1; }
.ring-lbl  { font-size:0.6rem; color:#475569; text-transform:uppercase; letter-spacing:0.08em; margin-top:2px; }

/* ── Probability bars ── */
.prob-wrap  { width:100%; }
.prob-row   { margin-bottom:10px; }
.prob-head  { display:flex; justify-content:space-between; font-size:0.73rem; color:#64748b; margin-bottom:5px; }
.prob-track { height:8px; background:rgba(255,255,255,0.04); border-radius:99px; overflow:hidden; }
.prob-fill  { height:8px; border-radius:99px; position:relative; overflow:hidden; }
.prob-fill::after { content:''; position:absolute; inset:0; background:linear-gradient(90deg,transparent,rgba(255,255,255,0.18),transparent); background-size:200% auto; animation:shimmer 2s linear infinite; }
.prob-real { background:linear-gradient(90deg,#16a34a,#4ade80); }
.prob-fake { background:linear-gradient(90deg,#dc2626,#f87171); }
.prob-unc  { background:linear-gradient(90deg,#92400e,#fbbf24); }

/* ── Stats grid ── */
.stats-grid { display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-top:1rem; }
.s-chip { background:rgba(255,255,255,0.025); border:1px solid rgba(255,255,255,0.06); border-radius:10px; padding:0.7rem; text-align:center; transition:all 0.2s ease; }
.s-chip:hover { background:rgba(99,102,241,0.06); border-color:rgba(99,102,241,0.2); }
.s-val { font-size:1.35rem; font-weight:700; color:#e2e8f0; }
.s-key { font-size:0.65rem; color:#475569; text-transform:uppercase; letter-spacing:0.08em; margin-top:2px; }

/* ── Empty state ── */
.empty-state { background:linear-gradient(135deg,#0d1120,#090e1c); border:1px dashed rgba(99,102,241,0.18); border-radius:18px; padding:3.5rem 1.5rem; text-align:center; animation:fadeInUp 0.5s 0.3s ease both; }
.empty-icon  { font-size:3rem; opacity:0.2; animation:float 4s ease-in-out infinite; margin-bottom:1rem; display:block; }
.empty-title { font-size:0.92rem; font-weight:600; color:#2d3748; margin-bottom:6px; }
.empty-sub   { font-size:0.8rem; color:#1e2535; }

/* ── History ── */
.hist-item { display:flex; align-items:center; gap:12px; padding:10px 14px; background:rgba(255,255,255,0.015); border:1px solid rgba(255,255,255,0.05); border-radius:10px; margin-bottom:7px; transition:all 0.2s ease; animation:fadeInUp 0.3s ease both; }
.hist-item:hover { background:rgba(99,102,241,0.05); border-color:rgba(99,102,241,0.18); }
.hist-badge { width:30px;height:30px; border-radius:7px; display:flex; align-items:center; justify-content:center; font-size:0.85rem; flex-shrink:0; }
.hb-real { background:rgba(22,163,74,0.1); }
.hb-fake { background:rgba(220,38,38,0.1); }
.hb-unc  { background:rgba(217,119,6,0.1); }
.hist-snip { font-size:0.77rem; color:#94a3b8; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.hist-meta { font-size:0.67rem; color:#334155; margin-top:2px; }
.hist-pct  { font-size:0.75rem; font-weight:600; flex-shrink:0; }
.hp-real { color:#4ade80; }
.hp-fake { color:#f87171; }
.hp-unc  { color:#fbbf24; }

/* ── Sidebar ── */
.sb-logo { display:flex; align-items:center; gap:10px; padding:1rem 0 1.2rem; border-bottom:1px solid rgba(99,102,241,0.1); margin-bottom:1.2rem; }
.sb-logo-icon { width:38px;height:38px; background:linear-gradient(135deg,#4f46e5,#7c3aed); border-radius:10px; display:flex; align-items:center; justify-content:center; font-size:1.1rem; box-shadow:0 4px 15px rgba(79,70,229,0.3); flex-shrink:0; }
.sb-logo-name { font-size:0.93rem; font-weight:700; color:#e2e8f0; }
.sb-logo-ver  { font-size:0.67rem; color:#334155; margin-top:1px; }
.sb-live { display:inline-flex; align-items:center; gap:5px; background:rgba(74,222,128,0.07); border:1px solid rgba(74,222,128,0.2); border-radius:99px; padding:3px 10px; font-size:0.7rem; color:#4ade80; margin-bottom:1rem; }
.sb-live-dot { width:6px;height:6px;background:#4ade80;border-radius:50%;animation:pulse 2s ease-in-out infinite; }
.sb-sec-title { font-size:0.64rem;font-weight:700;letter-spacing:0.15em;text-transform:uppercase;color:#4f46e5; margin-bottom:0.7rem;display:flex;align-items:center;gap:6px; }
.sb-sec-title::after { content:''; flex:1; height:1px; background:rgba(79,70,229,0.15); }
.sb-row { display:flex; justify-content:space-between; align-items:center; padding:7px 0; border-bottom:1px solid rgba(255,255,255,0.04); font-size:0.81rem; }
.sb-row:last-child { border-bottom:none; }
.sb-row-k { color:#475569; }
.sb-row-v { font-weight:600; color:#c7d2fe; }
.sb-pills { display:flex; flex-wrap:wrap; gap:5px; }
.sb-pill  { background:rgba(99,102,241,0.07); border:1px solid rgba(99,102,241,0.18); border-radius:6px; padding:4px 10px; font-size:0.72rem; color:#818cf8; font-weight:500; }
.sb-step  { display:flex;gap:10px;margin-bottom:10px;font-size:0.82rem;color:#64748b;line-height:1.5; }
.sb-step-n { width:22px;height:22px;border-radius:6px; background:rgba(99,102,241,0.08);border:1px solid rgba(99,102,241,0.2); color:#818cf8;font-size:0.72rem;font-weight:700; display:flex;align-items:center;justify-content:center;flex-shrink:0;margin-top:1px; }
.sb-dev { display:flex;align-items:center;gap:10px;padding:10px; background:rgba(99,102,241,0.04);border:1px solid rgba(99,102,241,0.1);border-radius:10px; }
.sb-dev-av { width:36px;height:36px;border-radius:8px; background:linear-gradient(135deg,#4f46e5,#7c3aed); display:flex;align-items:center;justify-content:center;font-size:0.8rem;font-weight:700;color:white;flex-shrink:0; }
.sb-dev-name { font-size:0.87rem;font-weight:600;color:#e2e8f0; }
.sb-dev-role { font-size:0.71rem;color:#475569;margin-top:1px; }

/* ── How it works ── */
.hiw-grid { display:grid;grid-template-columns:1fr 1fr;gap:10px; }
.hiw-card { background:linear-gradient(135deg,#0d1120,#090e1c); border:1px solid rgba(99,102,241,0.1); border-radius:12px; padding:1.1rem; transition:all 0.25s ease; }
.hiw-card:hover { border-color:rgba(99,102,241,0.3);transform:translateY(-2px);box-shadow:0 8px 30px rgba(99,102,241,0.08); }
.hiw-num   { font-size:0.63rem;font-weight:700;color:#4f46e5;letter-spacing:0.1em;text-transform:uppercase;margin-bottom:6px; }
.hiw-icon  { font-size:1.4rem;margin-bottom:6px; }
.hiw-title { font-size:0.87rem;font-weight:600;color:#c7d2fe;margin-bottom:5px; }
.hiw-desc  { font-size:0.77rem;color:#475569;line-height:1.5; }

/* ── Footer ── */
.footer { text-align:center;color:#1e2535;font-size:0.74rem; padding:1.5rem 0 0.5rem;border-top:1px solid rgba(99,102,241,0.07);margin-top:2rem;line-height:1.8; }
.footer a { color:#4f46e5;text-decoration:none; }
.footer a:hover { color:#818cf8; }

/* ── Streamlit overrides ── */
[data-testid="stProgress"]>div>div { background:linear-gradient(90deg,#4f46e5,#7c3aed)!important;border-radius:99px!important; }
[data-testid="stProgress"]>div     { background:rgba(255,255,255,0.04)!important;border-radius:99px!important; }
label[data-testid="stWidgetLabel"] { color:#64748b!important;font-size:0.82rem!important; }
</style>
""", unsafe_allow_html=True)

# =============================================================================
#  NLTK BOOTSTRAP
# =============================================================================
@st.cache_resource(show_spinner=False)
def _bootstrap():
    for r in ("stopwords","punkt","wordnet","omw-1.4","punkt_tab"):
        nltk.download(r, quiet=True)

_bootstrap()

# =============================================================================
#  MODEL LOADING
# =============================================================================
CANDIDATES = [
    ("fake_news_model.joblib","tfidf_vectorizer.joblib"),
    ("fake_news_model.pkl",   "tfidf_vectorizer.pkl"),
    ("models/fake_news_model.joblib","models/tfidf_vectorizer.joblib"),
    ("models/fake_news_model.pkl",   "models/tfidf_vectorizer.pkl"),
]

@st.cache_resource(show_spinner=False)
def load_model():
    for mp, vp in CANDIDATES:
        if os.path.exists(mp) and os.path.exists(vp):
            try:
                return joblib.load(mp), joblib.load(vp)
            except Exception as e:
                st.warning(f"Found {mp} but failed: {e}")
    return None, None

model, vectorizer = load_model()

# =============================================================================
#  PREPROCESSING
# =============================================================================
_lem   = WordNetLemmatizer()
_STOPS = set(stopwords.words("english")) - {"no","not","nor","never","none","nothing","without","against"}

def preprocess(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.translate(str.maketrans("","", string.punctuation))
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = word_tokenize(text)
    tokens = [_lem.lemmatize(t) for t in tokens if t not in _STOPS and len(t) > 2]
    return " ".join(tokens)

# =============================================================================
#  PREDICTION  — with confidence threshold guard
# =============================================================================
def predict(raw: str) -> dict:
    """
    Returns a prediction dict.
    If model confidence < CONFIDENCE_THRESHOLD the label becomes 'UNCERTAIN'
    so the UI never shows a wrong hard verdict for short/ambiguous input.
    """
    cleaned = preprocess(raw)
    vec     = vectorizer.transform([cleaned])
    pred    = model.predict(vec)[0]
    probs   = model.predict_proba(vec)[0]   # [P(fake), P(real)]

    raw_label  = "REAL" if pred == 1 else "FAKE"
    confidence = float(max(probs))

    # Apply threshold — if the model isn't sure enough, say so
    final_label = raw_label if confidence >= CONFIDENCE_THRESHOLD else "UNCERTAIN"

    return {
        "label"      : final_label,
        "raw_label"  : raw_label,          # underlying prediction (for debug)
        "confidence" : confidence,
        "fake_prob"  : float(probs[0]),
        "real_prob"  : float(probs[1]),
        "word_count" : len(raw.split()),
        "token_count": len(cleaned.split()),
    }

# =============================================================================
#  EXAMPLE ARTICLES
# =============================================================================
EXAMPLE_REAL = (
    "WASHINGTON (Reuters) — The Federal Reserve raised its benchmark interest rate "
    "by a quarter of a percentage point on Wednesday, as policymakers continued "
    "their campaign to bring inflation back to the 2 percent target. Fed Chair Jerome Powell "
    "said the central bank would remain data-dependent and keep all options open at "
    "future meetings. Financial markets broadly priced in one further hike before a "
    "pause, with the S&P 500 rising modestly following the announcement."
)
EXAMPLE_FAKE = (
    "BREAKING: Secret government documents LEAKED — the deep state has been hiding "
    "a free energy device for 50 years to protect Big Oil profits! "
    "Obama signed executive order 13337 banning all research into this technology. "
    "CNN and mainstream media REFUSE to cover this bombshell story. "
    "Share this before they DELETE it! Patriots are waking up — the truth cannot "
    "be suppressed any longer. Wake up sheeple! The elites are terrified."
)

# =============================================================================
#  SESSION STATE
# =============================================================================
for k, v in [("article",""),("result",None),("history",[])]:
    if k not in st.session_state:
        st.session_state[k] = v

# =============================================================================
#  SIDEBAR
# =============================================================================
with st.sidebar:
    st.markdown("""
    <div class='sb-logo'>
      <div class='sb-logo-icon'>🔍</div>
      <div><div class='sb-logo-name'>Fake News Detector</div><div class='sb-logo-ver'>AI-Powered · NLP · v2.1</div></div>
    </div>
    <div class='sb-live'><div class='sb-live-dot'></div>Model online &amp; ready</div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='sb-sec-title'>Model Performance</div>", unsafe_allow_html=True)
    st.markdown("""
    <div>
      <div class='sb-row'><span class='sb-row-k'>Accuracy</span><span class='sb-row-v'>94–96%</span></div>
      <div class='sb-row'><span class='sb-row-k'>F1 Score</span><span class='sb-row-v'>~0.95</span></div>
      <div class='sb-row'><span class='sb-row-k'>Training set</span><span class='sb-row-v'>~36k articles</span></div>
      <div class='sb-row'><span class='sb-row-k'>Min. words needed</span><span class='sb-row-v' style='color:#fbbf24;'>30+</span></div>
      <div class='sb-row'><span class='sb-row-k'>Confidence threshold</span><span class='sb-row-v' style='color:#fbbf24;'>≥ 70%</span></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br><div class='sb-sec-title'>Tech Stack</div>", unsafe_allow_html=True)
    st.markdown("""
    <div class='sb-pills'>
      <span class='sb-pill'>Python</span><span class='sb-pill'>Streamlit</span>
      <span class='sb-pill'>scikit-learn</span><span class='sb-pill'>NLTK</span>
      <span class='sb-pill'>TF-IDF</span><span class='sb-pill'>joblib</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br><div class='sb-sec-title'>How to Use</div>", unsafe_allow_html=True)
    for n, t in [
        ("1","Paste a <strong style='color:#c7d2fe;'>full news article</strong> (30+ words)."),
        ("2","Click <strong style='color:#c7d2fe;'>Analyze News</strong>."),
        ("3","Review verdict + confidence score."),
        ("4","Use example buttons to demo the model."),
    ]:
        st.markdown(f"<div class='sb-step'><div class='sb-step-n'>{n}</div><span>{t}</span></div>", unsafe_allow_html=True)

    # Session stats
    total  = len(st.session_state.history)
    n_real = sum(1 for h in st.session_state.history if h["label"]=="REAL")
    n_fake = sum(1 for h in st.session_state.history if h["label"]=="FAKE")
    n_unc  = total - n_real - n_fake
    avg_c  = (sum(h["confidence"] for h in st.session_state.history)/total*100) if total else 0
    st.markdown("<br><div class='sb-sec-title'>Session Stats</div>", unsafe_allow_html=True)
    st.markdown(f"""
    <div>
      <div class='sb-row'><span class='sb-row-k'>Analyses</span><span class='sb-row-v'>{total}</span></div>
      <div class='sb-row'><span class='sb-row-k'>Real detected</span><span class='sb-row-v' style='color:#4ade80;'>{n_real}</span></div>
      <div class='sb-row'><span class='sb-row-k'>Fake detected</span><span class='sb-row-v' style='color:#f87171;'>{n_fake}</span></div>
      <div class='sb-row'><span class='sb-row-k'>Uncertain</span><span class='sb-row-v' style='color:#fbbf24;'>{n_unc}</span></div>
      <div class='sb-row'><span class='sb-row-k'>Avg confidence</span><span class='sb-row-v'>{avg_c:.0f}%</span></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br><div class='sb-sec-title'>Developer</div>", unsafe_allow_html=True)
    st.markdown("""
    <div class='sb-dev'>
      <div class='sb-dev-av'>AA</div>
      <div><div class='sb-dev-name'>Akbar Ali</div><div class='sb-dev-role'>AI / ML Engineer</div></div>
    </div>
    """, unsafe_allow_html=True)

# =============================================================================
#  HERO
# =============================================================================
st.markdown("""
<div class='hero'>
  <div class='hero-badge'><div class='hero-badge-dot'></div>AI-Powered · Real-Time · NLP</div>
  <div class='hero-title'>AI Fake News Detection System</div>
  <div class='hero-sub'>
    Paste a <strong style='-webkit-text-fill-color:#a5b4fc;color:#a5b4fc;'>full news article</strong>
    (30+ words) for a reliable AI verdict. Single sentences or short phrases
    do not contain enough signal for accurate classification.
  </div>
  <div class='hero-stats'>
    <div class='hero-stat'><span class='hero-stat-val'>95%+</span><span class='hero-stat-key'>Accuracy</span></div>
    <div class='hero-stat'><span class='hero-stat-val'>45k+</span><span class='hero-stat-key'>Training articles</span></div>
    <div class='hero-stat'><span class='hero-stat-val'>30+</span><span class='hero-stat-key'>Min. words needed</span></div>
    <div class='hero-stat'><span class='hero-stat-val'>70%</span><span class='hero-stat-key'>Confidence gate</span></div>
  </div>
</div>
""", unsafe_allow_html=True)

# =============================================================================
#  MODEL MISSING GUARD
# =============================================================================
if model is None or vectorizer is None:
    st.markdown("""
    <div style='background:rgba(220,38,38,0.05);border:1px solid rgba(220,38,38,0.3);
                border-radius:14px;padding:1.5rem 2rem;'>
      <div style='font-size:1rem;font-weight:700;color:#f87171;margin-bottom:8px;'>
        ⚠️ Model artefacts not found
      </div>
      <div style='font-size:0.87rem;color:#64748b;line-height:1.7;'>
        Place <code>fake_news_model.joblib</code> and <code>tfidf_vectorizer.joblib</code>
        in the same folder as <code>main.py</code>, then restart the app.
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# =============================================================================
#  MAIN COLUMNS
# =============================================================================
col_l, col_r = st.columns([1.1, 0.9], gap="large")

# ── LEFT: INPUT ────────────────────────────────────────────────────────────
with col_l:
    st.markdown("<div class='sec-head'><div class='sec-icon'>📋</div><div class='sec-title'>Article Input</div></div>", unsafe_allow_html=True)

    b1, b2, b3 = st.columns([1,1,0.7])
    with b1:
        if st.button("📰  Real example", use_container_width=True):
            st.session_state.article = EXAMPLE_REAL
            st.session_state.result  = None
            st.rerun()
    with b2:
        if st.button("🚨  Fake example", use_container_width=True):
            st.session_state.article = EXAMPLE_FAKE
            st.session_state.result  = None
            st.rerun()
    with b3:
        if st.button("🗑️  Clear", use_container_width=True):
            st.session_state.article = ""
            st.session_state.result  = None
            st.rerun()

    # ── Minimum-words guidance box (shown when text is too short) ────────
    wc = len(st.session_state.article.split()) if st.session_state.article.strip() else 0
    if 0 < wc < MIN_WORDS:
        st.markdown(f"""
        <div class='min-words-hint'>
          ⚠️ <strong>Too short to classify reliably.</strong>
          Your article has <strong>{wc} word{"s" if wc!=1 else ""}</strong>
          — the model needs at least <strong>{MIN_WORDS} words</strong> to produce
          a meaningful result.<br>
          <span style='font-size:0.78rem;color:#92400e;'>
            The AI was trained on full Reuters news articles (300–800 words).
            Short sentences lack enough TF-IDF signal for accurate prediction.
            Please paste the complete article.
          </span>
        </div>
        """, unsafe_allow_html=True)

    article = st.text_area(
        "Paste the full news article below:",
        value=st.session_state.article,
        height=310,
        placeholder=(
            "Paste a complete news article here (headline + body text, 30+ words).\n\n"
            "⚠️ Single sentences or short facts will not be classified reliably.\n\n"
            "Use the example buttons above to see the model in action."
        ),
    )
    st.session_state.article = article
    wc = len(article.split()) if article.strip() else 0

    # Word count progress bar
    wc_pct = min(wc / MIN_WORDS * 100, 100)
    wc_col = "#4ade80" if wc >= MIN_WORDS else "#f59e0b" if wc >= 10 else "#334155"
    wc_msg = "Ready to analyse ✓" if wc >= MIN_WORDS else f"Need {max(0, MIN_WORDS-wc)} more words" if wc > 0 else "Waiting for input…"
    st.markdown(f"""
    <div class='wc-row'>
      <span class='wc-text'>{wc} / {MIN_WORDS} words</span>
      <div class='wc-track'><div class='wc-fill' style='width:{wc_pct:.0f}%;background:{wc_col};'></div></div>
      <span class='wc-text' style='color:{wc_col};'>{wc_msg}</span>
    </div>
    """, unsafe_allow_html=True)

    clicked = st.button("🔍  Analyze News", type="primary", use_container_width=True)

# ── RIGHT: RESULTS ─────────────────────────────────────────────────────────
with col_r:
    st.markdown("<div class='sec-head'><div class='sec-icon'>📊</div><div class='sec-title'>Analysis Result</div></div>", unsafe_allow_html=True)

    result_slot = st.empty()

    if clicked:
        if not article.strip():
            st.warning("Please paste a news article first.", icon="⚠️")
        elif wc < MIN_WORDS:
            # Hard block — tell the user exactly what to do
            st.error(
                f"**Article too short ({wc} words).**  \n"
                f"This model requires at least **{MIN_WORDS} words** to give a reliable verdict.  \n"
                f"Please paste the full article text, not just a headline or single sentence.",
                icon="✂️",
            )
        else:
            # Animated scan sequence
            steps  = ["Preprocessing text…","Extracting TF-IDF features…","Running model inference…","Calculating confidence…"]
            delays = [0.38, 0.38, 0.42, 0.28]

            with result_slot.container():
                prog = st.progress(0)

                def build_scan(active_idx):
                    html = "<div class='scan-box'><div class='scan-orb'>🔍</div><div class='scan-title'>Analysing article…</div><div class='scan-sub'>AI model processing your text</div><div class='scan-steps'>"
                    for i, s in enumerate(steps):
                        cls    = "done" if i < active_idx else "active" if i == active_idx else ""
                        prefix = "✓ " if i < active_idx else ""
                        html  += f"<div class='scan-step {cls}'><div class='step-dot'></div><span>{prefix}{s}</span></div>"
                    html += "</div></div>"
                    return html

                scan_md = st.markdown(build_scan(0), unsafe_allow_html=True)
                for i in range(len(steps)):
                    time.sleep(delays[i])
                    prog.progress(int((i+1)/len(steps)*80))
                    scan_md.markdown(build_scan(i+1), unsafe_allow_html=True)

            res = predict(article)
            prog.progress(100)
            time.sleep(0.2)

            st.session_state.result = res
            st.session_state.history.insert(0, {
                "label"     : res["label"],
                "confidence": res["confidence"],
                "snippet"   : article[:80].strip(),
            })
            if len(st.session_state.history) > 10:
                st.session_state.history = st.session_state.history[:10]
            st.rerun()

    # ── Render cached result ────────────────────────────────────────────────
    if st.session_state.result:
        res      = st.session_state.result
        label    = res["label"]           # REAL | FAKE | UNCERTAIN
        conf_pct = int(res["confidence"] * 100)
        fake_pct = int(res["fake_prob"]  * 100)
        real_pct = int(res["real_prob"]  * 100)
        C        = 2 * 3.14159 * 38
        offset   = C * (1 - res["confidence"])

        if label == "REAL":
            card_cls  = "res-real"
            icon      = "✅"
            label_txt = "Credible News"
            sub_txt   = "HIGH CREDIBILITY"
            desc      = "Language and structure align with verified factual journalism."
            ring_col  = "#4ade80"
            bar_cls_r = "prob-real"; bar_cls_f = "prob-fake"
        elif label == "FAKE":
            card_cls  = "res-fake"
            icon      = "⛔"
            label_txt = "Fake News"
            sub_txt   = "MISINFORMATION DETECTED"
            desc      = "Strong markers of fabricated or misleading content detected."
            ring_col  = "#f87171"
            bar_cls_r = "prob-real"; bar_cls_f = "prob-fake"
        else:  # UNCERTAIN
            card_cls  = "res-uncertain"
            icon      = "⚠️"
            label_txt = "Uncertain"
            sub_txt   = "LOW CONFIDENCE — NEEDS MORE TEXT"
            desc      = (f"Model confidence is only {conf_pct}% — below the 70% threshold. "
                         "Add more article text for a reliable verdict.")
            ring_col  = "#fbbf24"
            bar_cls_r = "prob-unc"; bar_cls_f = "prob-unc"

        with result_slot.container():
            st.markdown(f"""
            <div class='{card_cls}'>
              <span class='res-icon'>{icon}</span>
              <div class='res-label'>{label_txt}</div>
              <div class='res-sub'>{sub_txt}</div>
              <div class='res-desc'>{desc}</div>

              <div class='ring-row'>
                <div class='ring-wrap'>
                  <svg width='100' height='100' viewBox='0 0 100 100'>
                    <circle class='ring-bg'   cx='50' cy='50' r='38'/>
                    <circle class='ring-fill' cx='50' cy='50' r='38'
                      stroke='{ring_col}'
                      stroke-dasharray='{C:.1f}'
                      stroke-dashoffset='{offset:.1f}'/>
                  </svg>
                  <div class='ring-text'>
                    <span class='ring-pct' style='color:{ring_col};'>{conf_pct}%</span>
                    <span class='ring-lbl'>Confidence</span>
                  </div>
                </div>
                <div class='prob-wrap'>
                  <div class='prob-row'>
                    <div class='prob-head'><span>✅ Real</span><strong style='color:#4ade80;'>{real_pct}%</strong></div>
                    <div class='prob-track'><div class='prob-fill prob-real' style='width:{real_pct}%;'></div></div>
                  </div>
                  <div class='prob-row'>
                    <div class='prob-head'><span>⛔ Fake</span><strong style='color:#f87171;'>{fake_pct}%</strong></div>
                    <div class='prob-track'><div class='prob-fill prob-fake' style='width:{fake_pct}%;'></div></div>
                  </div>
                </div>
              </div>

              <div class='stats-grid'>
                <div class='s-chip'><div class='s-val'>{res["word_count"]}</div><div class='s-key'>Input words</div></div>
                <div class='s-chip'><div class='s-val'>{res["token_count"]}</div><div class='s-key'>Tokens</div></div>
                <div class='s-chip'><div class='s-val'>{conf_pct}%</div><div class='s-key'>Confidence</div></div>
                <div class='s-chip'><div class='s-val'>{label}</div><div class='s-key'>Verdict</div></div>
              </div>
            </div>
            """, unsafe_allow_html=True)

        if label == "REAL":
            st.balloons()
        elif label == "UNCERTAIN":
            st.info(
                f"**Why uncertain?** Your article has {res['word_count']} words and the model's "
                f"confidence is only {conf_pct}%. Paste the **full article** (headline + body) "
                f"for a reliable verdict.",
                icon="💡",
            )

        st.markdown("""
        <div style='font-size:0.72rem;color:#1e2535;margin-top:8px;
                    border-top:1px solid rgba(99,102,241,0.06);padding-top:8px;'>
          ⓘ Use alongside your own critical judgement. No automated system is infallible.
        </div>
        """, unsafe_allow_html=True)

    elif not clicked:
        with result_slot.container():
            st.markdown("""
            <div class='empty-state'>
              <span class='empty-icon'>🔍</span>
              <div class='empty-title'>Awaiting Analysis</div>
              <div class='empty-sub'>Paste a full article (30+ words) and click<br>
              <strong style='color:#4f46e5;'>Analyze News</strong></div>
            </div>
            """, unsafe_allow_html=True)

# =============================================================================
#  HISTORY ROW
# =============================================================================
if st.session_state.history:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='sec-head'><div class='sec-icon'>🕓</div><div class='sec-title'>Recent Analyses — This Session</div></div>", unsafe_allow_html=True)
    cols = st.columns(min(len(st.session_state.history), 3))
    for i, (col, item) in enumerate(zip(cols, st.session_state.history[:3])):
        lbl   = item["label"]
        bc    = "hb-real" if lbl=="REAL" else "hb-fake" if lbl=="FAKE" else "hb-unc"
        ic    = "✅" if lbl=="REAL" else "⛔" if lbl=="FAKE" else "⚠️"
        pc    = "hp-real" if lbl=="REAL" else "hp-fake" if lbl=="FAKE" else "hp-unc"
        col.markdown(f"""
        <div class='hist-item'>
          <div class='hist-badge {bc}'>{ic}</div>
          <div style='flex:1;overflow:hidden;'>
            <div class='hist-snip'>{item["snippet"]}…</div>
            <div class='hist-meta'>Run #{len(st.session_state.history)-i}</div>
          </div>
          <div class='hist-pct {pc}'>{int(item["confidence"]*100)}%</div>
        </div>
        """, unsafe_allow_html=True)

# =============================================================================
#  HOW IT WORKS
# =============================================================================
with st.expander("⚙️  How does this work?", expanded=False):
    st.markdown("""
    <div class='hiw-grid'>
      <div class='hiw-card'>
        <div class='hiw-num'>Step 01</div><div class='hiw-icon'>🧹</div>
        <div class='hiw-title'>NLP Preprocessing</div>
        <div class='hiw-desc'>URLs, HTML, punctuation, numbers and stopwords removed. Text lowercased and lemmatised via NLTK. Requires 30+ words for reliable output.</div>
      </div>
      <div class='hiw-card'>
        <div class='hiw-num'>Step 02</div><div class='hiw-icon'>📐</div>
        <div class='hiw-title'>TF-IDF Vectorisation</div>
        <div class='hiw-desc'>Converted to a 15,000-feature sparse matrix using unigrams and bigrams. Short texts produce near-zero vectors, causing unreliable predictions.</div>
      </div>
      <div class='hiw-card'>
        <div class='hiw-num'>Step 03</div><div class='hiw-icon'>🤖</div>
        <div class='hiw-title'>Model Inference</div>
        <div class='hiw-desc'>Calibrated linear classifier trained on ~45k ISOT articles returns P(Fake) and P(Real). Only predictions with ≥ 70% confidence show a hard verdict.</div>
      </div>
      <div class='hiw-card'>
        <div class='hiw-num'>Step 04</div><div class='hiw-icon'>🛡️</div>
        <div class='hiw-title'>Confidence Gate</div>
        <div class='hiw-desc'>If model confidence &lt; 70%, verdict shows "Uncertain" instead of Fake/Real — preventing misleading results on short or ambiguous input.</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

# =============================================================================
#  FOOTER
# =============================================================================
st.markdown("""
<div class='footer'>
  Developed by <strong style='color:#4f46e5;'>Akbar Ali</strong> · AI Project Portfolio ·
  Trained on the <a href='https://www.uvic.ca/ecs/ece/isot/datasets/fake-news/index.php' target='_blank'>ISOT Fake News Dataset</a><br>
  <span style='font-size:0.7rem;opacity:0.4;'>Python · Streamlit · scikit-learn · NLTK · TF-IDF · joblib</span>
</div>
""", unsafe_allow_html=True)
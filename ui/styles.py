"""Custom dark modern AI research dashboard styling for Streamlit."""

import streamlit as st

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg-primary: #0b0f19;
    --bg-secondary: #111827;
    --bg-card: rgba(17, 24, 39, 0.85);
    --border-subtle: rgba(148, 163, 184, 0.16);
    --accent-primary: #38bdf8;
    --accent-secondary: #818cf8;
    --text-primary: #f1f5f9;
    --text-muted: #94a3b8;
    --success: #34d399;
    --warning: #fbbf24;
    --danger: #f87171;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background: radial-gradient(circle at 15% 10%, rgba(56, 189, 248, 0.08), transparent 35%),
                radial-gradient(circle at 85% 20%, rgba(129, 140, 248, 0.08), transparent 35%),
                #0b0f19;
    color: var(--text-primary);
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #0b0f19 100%);
    border-right: 1px solid var(--border-subtle);
}

.brand-header {
    padding: 0.75rem 0.9rem;
    border-radius: 14px;
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.14), rgba(129, 140, 248, 0.14));
    border: 1px solid rgba(56, 189, 248, 0.25);
    margin-bottom: 1rem;
}

.brand-title {
    font-size: 1.05rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #f8fafc;
    margin: 0;
}

.brand-subtitle {
    font-size: 0.75rem;
    color: #94a3b8;
    margin-top: 0.2rem;
}

.welcome-hero {
    padding: 2.2rem 2rem;
    border-radius: 18px;
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(30, 41, 59, 0.72));
    border: 1px solid rgba(56, 189, 248, 0.2);
    box-shadow: 0 20px 45px rgba(0, 0, 0, 0.35);
    margin: 1.2rem 0 1.6rem 0;
    animation: fadeSlideUp 0.4s ease-out;
}

.welcome-hero h1 {
    font-size: 1.85rem;
    font-weight: 700;
    background: linear-gradient(90deg, #f8fafc, #38bdf8, #818cf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.5rem;
}

.capability-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 0.9rem;
    margin-top: 1.2rem;
}

.capability-card {
    background: rgba(15, 23, 42, 0.75);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 0.95rem 1rem;
    transition: transform 0.2s ease, border-color 0.2s ease;
}

.capability-card:hover {
    transform: translateY(-2px);
    border-color: rgba(56, 189, 248, 0.45);
}

.capability-card h4 {
    font-size: 0.9rem;
    font-weight: 600;
    color: #e2e8f0;
    margin: 0 0 0.3rem 0;
}

.capability-card p {
    font-size: 0.8rem;
    color: #94a3b8;
    margin: 0;
    line-height: 1.4;
}

.route-badge {
    display: inline-block;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    background: rgba(56, 189, 248, 0.14);
    color: #7dd3fc;
    border: 1px solid rgba(56, 189, 248, 0.3);
    margin-bottom: 0.6rem;
}

.source-card {
    background: rgba(15, 23, 42, 0.75);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 0.75rem 0.95rem;
    margin-bottom: 0.55rem;
}

.source-card a {
    color: #38bdf8;
    text-decoration: none;
    font-weight: 600;
    font-size: 0.88rem;
}

.source-card a:hover {
    text-decoration: underline;
}

.source-meta {
    font-size: 0.75rem;
    color: #94a3b8;
    margin-top: 0.2rem;
}

.image-card {
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 0.75rem;
    margin-bottom: 0.85rem;
}

.image-caption {
    font-size: 0.76rem;
    color: #94a3b8;
    margin-top: 0.45rem;
}

.empty-image-state {
    background: rgba(15, 23, 42, 0.55);
    border: 1px dashed rgba(148, 163, 184, 0.25);
    border-radius: 12px;
    padding: 0.85rem 1rem;
    font-size: 0.8rem;
    color: #64748b;
    text-align: center;
    margin-bottom: 0.75rem;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.22rem 0.6rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 500;
}

.status-ok {
    background: rgba(52, 211, 153, 0.14);
    color: #34d399;
    border: 1px solid rgba(52, 211, 153, 0.3);
}

.status-err {
    background: rgba(248, 113, 113, 0.14);
    color: #fca5a5;
    border: 1px solid rgba(248, 113, 113, 0.3);
}

@keyframes fadeSlideUp {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
}
</style>
"""


def inject_styles() -> None:
    """Inject global custom CSS into the Streamlit page."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

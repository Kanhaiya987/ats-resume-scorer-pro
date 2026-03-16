import streamlit as st
from utils import (
    extract_text_from_pdf,
    calculate_final_ats_score,
    rank_missing_keywords,
    detect_weakest_section,
    get_ai_resume_suggestions,
    rewrite_weakest_section,
    get_fallback_resume_suggestions,
    retrieve_rag_context_lite
)

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="ATS Resume Scorer Pro",
    page_icon="📄",
    layout="wide"
)

# =========================
# PREMIUM DARK UI
# =========================
st.markdown("""
<style>
    .main {
        background-color: #0B1020;
        color: white;
    }

    .stApp {
        background-color: #0B1020;
        color: white;
    }

    h1, h2, h3, h4, h5, h6, p, label, div, span {
        color: white !important;
    }

    .metric-card {
        background: linear-gradient(135deg, #111827, #1F2937);
        padding: 18px;
        border-radius: 16px;
        border: 1px solid rgba(255,255,255,0.08);
        box-shadow: 0 4px 14px rgba(0,0,0,0.25);
        text-align: center;
        margin-bottom: 10px;
    }

    .metric-title {
        font-size: 16px;
        color: #CBD5E1 !important;
        margin-bottom: 8px;
    }

    .metric-value {
        font-size: 22px;
        font-weight: 700;
        color: #38BDF8 !important;
    }

    .section-box {
        background: linear-gradient(135deg, #111827, #1F2937);
        padding: 18px;
        border-radius: 16px;
        border: 1px solid rgba(255,255,255,0.08);
        margin-bottom: 18px;
    }

    .tag {
        display: inline-block;
        padding: 8px 14px;
        margin: 6px 6px 6px 0;
        border-radius: 999px;
        font-size: 14px;
        font-weight: 500;
        border: 1px solid;
    }

    .tag-green {
        background: rgba(34,197,94,0.15);
        color: #86EFAC !important;
        border-color: rgba(34,197,94,0.35);
    }

    .tag-red {
        background: rgba(239,68,68,0.15);
        color: #FCA5A5 !important;
        border-color: rgba(239,68,68,0.35);
    }

    .tag-blue {
        background: rgba(59,130,246,0.15);
        color: #93C5FD !important;
        border-color: rgba(59,130,246,0.35);
    }

    .tag-yellow {
        background: rgba(234,179,8,0.15);
        color: #FDE68A !important;
        border-color: rgba(234,179,8,0.35);
    }

    .small-note {
        color: #CBD5E1 !important;
        font-size: 14px;
    }
</style>
""", unsafe_allow_html=True)

# =========================
# HELPERS
# =========================
def verdict_message(score):
    if score >= 80:
        return "🟢 Excellent ATS Match - Strong chances"
    elif score >= 60:
        return "🟡 Good ATS Match - Can improve further"
    elif score >= 40:
        return "🟠 Average ATS Match - Needs improvement"
    else:
        return "🔴 Low ATS Match - Major optimization needed"


def render_tags_in_columns(items, tag_class="tag-blue", chunk_size=10):
    """
    Show keywords in multiple columns.
    Every 10 items creates a new column.
    """
    if not items:
        st.info("No items to display.")
        return

    chunks = [items[i:i + chunk_size] for i in range(0, len(items), chunk_size)]
    cols = st.columns(len(chunks))

    for col, chunk in zip(cols, chunks):
        with col:
            for item in chunk:
                st.markdown(
                    f"<span class='tag {tag_class}'>{item}</span>",
                    unsafe_allow_html=True
                )


def build_report_text(results, top_missing_keywords, weakest_section, rewritten_section, ai_suggestions):
    ai_text = ""
    if isinstance(ai_suggestions, list):
        ai_text = "\n".join([f"- {item}" for item in ai_suggestions])
    else:
        ai_text = str(ai_suggestions)

    report = f"""
ATS RESUME SCORER REPORT
========================

FINAL ATS SCORE: {results['final_score']}/100
KEYWORD SCORE: {results['keyword_score']}/100
SIMILARITY SCORE: {results['similarity_score']}/100
SECTION SCORE: {results['section_score']}/100
FORMATTING SCORE: {results['formatting_score']}/100

MATCHED KEYWORDS:
{', '.join(results['matched_keywords']) if results['matched_keywords'] else 'None'}

MISSING KEYWORDS:
{', '.join(results['missing_keywords']) if results['missing_keywords'] else 'None'}

TOP 5 HIGH-PRIORITY MISSING KEYWORDS:
{', '.join(top_missing_keywords) if top_missing_keywords else 'None'}

RESUME SECTIONS FOUND:
{', '.join(results['found_sections']) if results['found_sections'] else 'None'}

MISSING RESUME SECTIONS:
{', '.join(results['missing_sections']) if results['missing_sections'] else 'None'}

FORMATTING SUGGESTIONS:
{chr(10).join(results['formatting_tips']) if results['formatting_tips'] else 'Resume formatting looks good!'}

WEAKEST SECTION:
{weakest_section}

REWRITTEN WEAKEST SECTION:
{rewritten_section}

AI RESUME OPTIMIZATION SUGGESTIONS:
{ai_text}
"""
    return report.strip()


# =========================
# HEADER
# =========================
st.title("📄 ATS Resume Scorer Pro")
st.markdown(
    "<p class='small-note'>Lite Hackathon Version • RAG-powered local retrieval • ATS scoring • AI suggestions • Downloadable report</p>",
    unsafe_allow_html=True
)

# =========================
# INPUTS
# =========================
uploaded_file = st.file_uploader("Upload Resume (PDF only)", type=["pdf"])
job_description = st.text_area("Paste Job Description Here", height=220)

# =========================
# MAIN LOGIC
# =========================
if uploaded_file is not None and job_description.strip():
    resume_text = extract_text_from_pdf(uploaded_file)

    if resume_text.startswith("Error"):
        st.error(resume_text)
    else:
        with st.expander("📄 View Extracted Resume Text"):
            st.text_area("Extracted Resume Text", resume_text, height=250)

        # ATS calculation
        results = calculate_final_ats_score(resume_text, job_description)

        # Lightweight local RAG retrieval
        rag_context = retrieve_rag_context_lite(job_description, top_k=5)

        # Top missing keywords
        top_missing_keywords = rank_missing_keywords(job_description, results["missing_keywords"], top_n=5)

        # Weakest section
        weakest_section, weakest_section_text = detect_weakest_section(resume_text)

        # =========================
        # FINAL SCORE
        # =========================
        st.subheader("🏆 Final ATS Score")
        st.markdown("### " + f"{results['final_score']}/100")
        st.progress(results["final_score"] / 100)
        st.info(verdict_message(results["final_score"]))

        # =========================
        # SCORE BREAKDOWN
        # =========================
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.markdown(
                f"""
                <div class='metric-card'>
                    <div class='metric-title'>Keyword Score</div>
                    <div class='metric-value'>{results['keyword_score']}/100</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col2:
            st.markdown(
                f"""
                <div class='metric-card'>
                    <div class='metric-title'>Similarity Score</div>
                    <div class='metric-value'>{results['similarity_score']}/100</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col3:
            st.markdown(
                f"""
                <div class='metric-card'>
                    <div class='metric-title'>Section Score</div>
                    <div class='metric-value'>{results['section_score']}/100</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col4:
            st.markdown(
                f"""
                <div class='metric-card'>
                    <div class='metric-title'>Formatting Score</div>
                    <div class='metric-value'>{results['formatting_score']}/100</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        # =========================
        # KEYWORDS SIDE BY SIDE
        # =========================
        st.markdown("---")
        kw_col1, kw_col2 = st.columns(2)

        with kw_col1:
            st.subheader("🎯 Matched Keywords")
            if results["matched_keywords"]:
                render_tags_in_columns(results["matched_keywords"], tag_class="tag-blue", chunk_size=10)
            else:
                st.warning("No matched keywords found.")

        with kw_col2:
            st.subheader("❌ Missing Keywords")
            if results["missing_keywords"]:
                render_tags_in_columns(results["missing_keywords"], tag_class="tag-red", chunk_size=10)
            else:
                st.success("No missing keywords. Great match!")

        # =========================
        # TOP 5 HIGH PRIORITY MISSING
        # =========================
        st.markdown("---")
        st.subheader("🚨 Top 5 High-Priority Missing Keywords")
        if top_missing_keywords:
            for kw in top_missing_keywords:
                st.markdown(f"<span class='tag tag-yellow'>{kw}</span>", unsafe_allow_html=True)
        else:
            st.success("No high-priority missing keywords.")

        # =========================
        # RESUME SECTIONS
        # =========================
        st.markdown("---")
        sec_col1, sec_col2 = st.columns(2)

        with sec_col1:
            st.subheader("📂 Resume Sections Found")
            if results["found_sections"]:
                for sec in results["found_sections"]:
                    st.markdown(f"<span class='tag tag-green'>{sec}</span>", unsafe_allow_html=True)
            else:
                st.warning("No major sections detected.")

        with sec_col2:
            st.subheader("⚠️ Missing Resume Sections")
            if results["missing_sections"]:
                for sec in results["missing_sections"]:
                    st.markdown(f"<span class='tag tag-red'>{sec}</span>", unsafe_allow_html=True)
            else:
                st.success("All key sections are present.")

        # =========================
        # FORMATTING
        # =========================
        st.markdown("---")
        st.subheader("🛠️ Formatting Suggestions")
        if results["formatting_tips"]:
            for tip in results["formatting_tips"]:
                st.warning(tip)
        else:
            st.success("Resume formatting looks good!")

        # =========================
        # AI SUGGESTIONS
        # =========================
        st.markdown("---")
        st.subheader("🧠 AI Resume Optimization Suggestions")

        ai_suggestions = []
        if st.button("Generate AI Suggestions"):
            with st.spinner("Generating AI suggestions..."):
                ai_suggestions = get_ai_resume_suggestions(
                    resume_text,
                    job_description,
                    results["missing_keywords"],
                    rag_context
                )

                if isinstance(ai_suggestions, list):
                    for item in ai_suggestions:
                        st.success(item)
                else:
                    st.info(ai_suggestions)

        # fallback if button not clicked
        if not ai_suggestions:
            ai_suggestions = get_fallback_resume_suggestions(
                top_missing_keywords,
                results["final_score"]
            )

        # =========================
        # WEAKEST SECTION REWRITE
        # =========================
        st.markdown("---")
        st.subheader("✍️ Weakest Section Rewrite")

        st.markdown(f"**Detected Weakest Section:** `{weakest_section}`")

        if weakest_section_text.strip():
            with st.expander("📄 Current Weakest Section Text"):
                st.text_area("Weakest Section Content", weakest_section_text, height=180)

        if st.button("Rewrite Weakest Section with AI"):
            with st.spinner("Rewriting weakest section..."):
                rewritten_section = rewrite_weakest_section(
                    weakest_section,
                    weakest_section_text,
                    job_description,
                    top_missing_keywords,
                    rag_context
                )

                st.success("Rewritten section generated successfully!")
                st.text_area("Improved ATS-Friendly Version", rewritten_section, height=220)
        else:
            rewritten_section = "Click the button above to generate rewritten section."

        # =========================
        # RAG CONTEXT PREVIEW (Hackathon bonus)
        # =========================
        st.markdown("---")
        with st.expander("📚 View Retrieved Local RAG Context (Hackathon Bonus)"):
            if rag_context:
                for i, ctx in enumerate(rag_context, start=1):
                    st.markdown(f"**Context {i}:**")
                    st.code(ctx[:1200])
            else:
                st.info("No local RAG context found. Add more files in data/job_descriptions and data/ats_rules.")

        # =========================
        # DOWNLOAD REPORT
        # =========================
        st.markdown("---")
        st.subheader("📄 Export ATS Report")

        report_text = build_report_text(
            results,
            top_missing_keywords,
            weakest_section,
            rewritten_section,
            ai_suggestions
        )

        st.download_button(
            label="📥 Download ATS Report",
            data=report_text,
            file_name="ats_resume_report.txt",
            mime="text/plain"
        )

# =========================
# EMPTY STATE
# =========================
else:
    st.info("👆 Upload a PDF resume and paste a job description to begin ATS analysis.")
import os
import re
import streamlit as st
import pdfplumber
from google import genai
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =========================
# ENV / CONFIG
# =========================
GEMINI_API_KEY = st.secrets.get("GEMINI_API_KEY", os.getenv("GEMINI_API_KEY"))

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found. Add it in Streamlit secrets or local environment.")

JOB_DESC_FOLDER = "data/job_descriptions"
ATS_RULES_FOLDER = "data/ats_rules"

# Basic stopwords
STOPWORDS = {
    "and", "or", "the", "a", "an", "to", "for", "of", "in", "on", "with", "is", "are",
    "be", "as", "at", "by", "from", "this", "that", "it", "will", "can", "we", "you",
    "your", "our", "their", "have", "has", "had", "using", "use", "used", "should",
    "must", "into", "than", "more", "less", "such", "also", "ability", "strong", "good",
    "candidate", "experience", "knowledge", "skills", "work", "working", "responsible",
    "role", "job", "developer", "engineer"
}

# Indian resume-friendly sections
SECTION_KEYWORDS = {
    "Skills": ["skills", "technical skills", "technologies", "core competencies"],
    "Projects": ["projects", "academic projects", "personal projects"],
    "Experience": ["experience", "work experience", "professional experience", "internship", "internships"],
    "Education": ["education", "academic background", "qualifications", "cgpa", "10th", "12th", "b.tech", "bca", "mca", "diploma"],
    "Summary": ["summary", "professional summary", "profile", "career objective", "objective"],
    "Certifications": ["certifications", "certificates", "courses", "training"]
}


# =========================
# PDF EXTRACTION
# =========================
def extract_text_from_pdf(pdf_file):
    text = ""
    try:
        with pdfplumber.open(pdf_file) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text.strip()
    except Exception as e:
        return f"Error reading PDF: {str(e)}"


# =========================
# TEXT HELPERS
# =========================
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9+#.\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_words(text):
    words = set(re.findall(r"\b[a-zA-Z][a-zA-Z0-9+#.]{1,}\b", text.lower()))
    words = {word for word in words if word not in STOPWORDS}
    return words


def read_all_text_files(folder_path):
    documents = []
    if not os.path.exists(folder_path):
        return documents

    for filename in os.listdir(folder_path):
        if filename.endswith(".txt"):
            file_path = os.path.join(folder_path, filename)
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    text = f.read().strip()
                    if text:
                        documents.append((filename, text))
            except Exception:
                pass

    return documents


# =========================
# LITE RAG RETRIEVAL
# =========================
def retrieve_rag_context_lite(query_text, top_k=5):
    """
    Lightweight local retrieval:
    - Reads local JD + ATS rule files
    - Scores them using TF-IDF cosine similarity against current JD
    - Returns top relevant text chunks
    """
    all_docs = []
    all_docs.extend(read_all_text_files(JOB_DESC_FOLDER))
    all_docs.extend(read_all_text_files(ATS_RULES_FOLDER))

    if not all_docs:
        return []

    doc_texts = [doc[1] for doc in all_docs]

    try:
        corpus = [query_text] + doc_texts
        vectorizer = TfidfVectorizer(stop_words="english")
        tfidf_matrix = vectorizer.fit_transform(corpus)

        query_vector = tfidf_matrix[0:1]
        doc_vectors = tfidf_matrix[1:]

        similarities = cosine_similarity(query_vector, doc_vectors)[0]

        scored_docs = list(zip(all_docs, similarities))
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        top_docs = scored_docs[:top_k]
        return [doc[0][1] for doc in top_docs]

    except Exception:
        # Simple fallback: return first few docs
        return [doc[1] for doc in all_docs[:top_k]]


# =========================
# KEYWORD SCORE
# =========================
def calculate_keyword_score(resume_text, job_description):
    resume_words = extract_words(resume_text)
    job_words = extract_words(job_description)

    matched_keywords = sorted(list(resume_words.intersection(job_words)))
    missing_keywords = sorted(list(job_words - resume_words))

    if len(job_words) == 0:
        keyword_score = 0
    else:
        keyword_score = int((len(matched_keywords) / len(job_words)) * 100)

    return keyword_score, matched_keywords, missing_keywords


# =========================
# SIMILARITY SCORE
# =========================
def calculate_similarity_score(resume_text, job_description):
    try:
        documents = [resume_text, job_description]
        vectorizer = TfidfVectorizer(stop_words="english")
        tfidf_matrix = vectorizer.fit_transform(documents)
        similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        return int(similarity * 100)
    except Exception:
        return 0


# =========================
# SECTION CHECK
# =========================
def check_resume_sections(resume_text):
    text_lower = resume_text.lower()
    found_sections = []
    missing_sections = []

    for section_name, keywords in SECTION_KEYWORDS.items():
        found = any(keyword in text_lower for keyword in keywords)
        if found:
            found_sections.append(section_name)
        else:
            missing_sections.append(section_name)

    section_score = int((len(found_sections) / len(SECTION_KEYWORDS)) * 100)
    return section_score, found_sections, missing_sections


# =========================
# FORMATTING CHECK
# =========================
def check_formatting(resume_text):
    tips = []
    score = 100

    if len(resume_text.split()) < 180:
        tips.append("Resume content is too short. ATS may consider it incomplete.")
        score -= 15

    if len(resume_text.split()) > 1200:
        tips.append("Resume is too long. Keep it concise and ATS-friendly (ideally 1–2 pages).")
        score -= 10

    if not re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", resume_text):
        tips.append("Email address not detected. Add a professional email at the top.")
        score -= 15

    if not re.search(r"(\+91[\s-]?)?[6-9]\d{9}", resume_text):
        tips.append("Phone number not detected. Add a valid contact number.")
        score -= 10

    special_char_count = len(re.findall(r"[|<>~`{}[\]\\]", resume_text))
    if special_char_count > 10:
        tips.append("Excessive special characters detected. This may break ATS parsing.")
        score -= 10

    if len(resume_text.splitlines()) < 8:
        tips.append("Low structural formatting detected. Use clear headings and bullet sections.")
        score -= 10

    if "  " in resume_text:
        tips.append("Possible multi-column or spacing-heavy formatting detected. ATS may parse this poorly.")
        score -= 5

    bullet_count = len(re.findall(r"[•\-]", resume_text))
    if bullet_count < 3:
        tips.append("Very few bullet points detected. Use bullet points for projects and experience.")
        score -= 10

    if score < 0:
        score = 0

    return score, tips


# =========================
# FINAL ATS SCORE
# =========================
def calculate_final_ats_score(resume_text, job_description):
    keyword_score, matched_keywords, missing_keywords = calculate_keyword_score(resume_text, job_description)
    similarity_score = calculate_similarity_score(resume_text, job_description)
    section_score, found_sections, missing_sections = check_resume_sections(resume_text)
    formatting_score, formatting_tips = check_formatting(resume_text)

    final_score = int(
        (0.40 * keyword_score) +
        (0.30 * similarity_score) +
        (0.20 * section_score) +
        (0.10 * formatting_score)
    )

    return {
        "final_score": final_score,
        "keyword_score": keyword_score,
        "similarity_score": similarity_score,
        "section_score": section_score,
        "formatting_score": formatting_score,
        "matched_keywords": matched_keywords,
        "missing_keywords": missing_keywords,
        "found_sections": found_sections,
        "missing_sections": missing_sections,
        "formatting_tips": formatting_tips
    }


# =========================
# TOP 5 MISSING KEYWORDS
# =========================
def rank_missing_keywords(job_description, missing_keywords, top_n=5):
    if not missing_keywords:
        return []

    jd_words = re.findall(r"\b[a-zA-Z][a-zA-Z0-9+#.]{1,}\b", job_description.lower())

    freq_map = {}
    for word in jd_words:
        if word in missing_keywords:
            freq_map[word] = freq_map.get(word, 0) + 1

    ranked = sorted(
        missing_keywords,
        key=lambda w: (-freq_map.get(w, 0), w)
    )

    return ranked[:top_n]


# =========================
# SECTION EXTRACTION / WEAKEST
# =========================
def extract_section_text(resume_text, section_name):
    lines = resume_text.splitlines()
    lines = [line.strip() for line in lines if line.strip()]

    section_patterns = SECTION_KEYWORDS.get(section_name, [])
    start_idx = None

    for i, line in enumerate(lines):
        line_lower = line.lower()
        if any(pattern in line_lower for pattern in section_patterns):
            start_idx = i
            break

    if start_idx is None:
        return ""

    end_idx = len(lines)
    for j in range(start_idx + 1, len(lines)):
        line_lower = lines[j].lower()
        for other_section, patterns in SECTION_KEYWORDS.items():
            if other_section != section_name and any(p in line_lower for p in patterns):
                end_idx = j
                break
        if end_idx != len(lines):
            break

    section_text = "\n".join(lines[start_idx:end_idx])
    return section_text.strip()


def detect_weakest_section(resume_text):
    section_scores = {}
    section_texts = {}

    for section_name in SECTION_KEYWORDS.keys():
        text = extract_section_text(resume_text, section_name)
        section_texts[section_name] = text

        if not text:
            section_scores[section_name] = 0
        else:
            word_count = len(text.split())
            if word_count >= 80:
                section_scores[section_name] = 100
            elif word_count >= 40:
                section_scores[section_name] = 70
            elif word_count >= 15:
                section_scores[section_name] = 40
            else:
                section_scores[section_name] = 20

    weakest_section = min(section_scores, key=section_scores.get)
    return weakest_section, section_texts.get(weakest_section, "")


# =========================
# AI SUGGESTIONS
# =========================
def get_ai_resume_suggestions(resume_text, job_description, missing_keywords, rag_context):
    if not GEMINI_API_KEY:
        return "⚠️ Gemini API key not found. Add GEMINI_API_KEY in your .env file."

    prompt = f"""
You are an expert ATS resume reviewer.

Use the retrieved local ATS knowledge context below to ground your analysis.

RAG Context:
{chr(10).join(rag_context[:5])}

Resume:
{resume_text[:4000]}

Job Description:
{job_description[:3000]}

Top Missing Keywords:
{', '.join(missing_keywords[:10]) if missing_keywords else 'None'}

Task:
Provide exactly 5 short, practical, ATS-focused suggestions.

Rules:
- Keep each suggestion actionable
- Focus on ATS optimization
- Mention keywords, projects, skills, and phrasing
- Do not be generic
"""

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)

        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt
        )

        if response and hasattr(response, "text") and response.text:
            suggestions = [line.strip("•- ").strip() for line in response.text.split("\n") if line.strip()]
            return suggestions[:5] if suggestions else ["Add more job-specific keywords and improve alignment with the job description."]

        return "⚠️ AI model returned empty response."

    except Exception as e:
        error_msg = str(e)

        if "quota" in error_msg.lower() or "429" in error_msg or "resource_exhausted" in error_msg.lower():
            return (
                "⚠️ Gemini free-tier quota exceeded right now.\n\n"
                "What to do:\n"
                "1. Wait 1–5 minutes and try again\n"
                "2. Create a new API key / new Google AI Studio project\n"
                "3. Enable billing if needed\n"
                "4. Use fallback suggestions below\n\n"
                "✅ ATS analysis still works correctly. Only AI generation is temporarily rate-limited."
            )

        return f"⚠️ Error generating AI suggestions: {error_msg}"


# =========================
# REWRITE WEAKEST SECTION
# =========================
def rewrite_weakest_section(section_name, section_text, job_description, top_missing_keywords, rag_context):
    if not GEMINI_API_KEY:
        return fallback_rewrite_section(section_name, section_text, top_missing_keywords)

    if not section_text.strip():
        return fallback_rewrite_section(section_name, section_text, top_missing_keywords)

    prompt = f"""
You are an expert ATS resume writer.

Use the local ATS context below to improve the weakest resume section.

RAG Context:
{chr(10).join(rag_context[:5])}

Weakest Resume Section Name:
{section_name}

Current Section Text:
{section_text[:2000]}

Target Job Description:
{job_description[:2500]}

Top Missing Keywords:
{', '.join(top_missing_keywords) if top_missing_keywords else 'None'}

Task:
Rewrite ONLY this section in a stronger ATS-friendly way.

Rules:
- Keep it concise
- Make it realistic for a student/fresher if applicable
- Include relevant missing keywords naturally
- Return only the rewritten section
"""

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)

        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt
        )

        if response and hasattr(response, "text") and response.text:
            return response.text.strip()

        return fallback_rewrite_section(section_name, section_text, top_missing_keywords)

    except Exception:
        return fallback_rewrite_section(section_name, section_text, top_missing_keywords)


# =========================
# FALLBACKS
# =========================
def get_fallback_resume_suggestions(missing_keywords, final_score):
    suggestions = []

    if final_score < 60:
        suggestions.append("Your ATS score is below 60. Add more job-specific keywords and improve resume alignment with the job description.")

    if missing_keywords:
        suggestions.append(f"Add these high-priority missing keywords where relevant: {', '.join(missing_keywords[:5])}")

    suggestions.append("Improve your Professional Summary by mentioning your target role and core technologies.")
    suggestions.append("Mention at least 2 strong projects with technologies used, features built, and measurable outcomes.")
    suggestions.append("Add role-specific bullet points such as API development, testing, database integration, deployment, or debugging.")
    suggestions.append("Use strong action verbs like Developed, Built, Implemented, Designed, Integrated, Tested, and Optimized.")

    return suggestions[:5]


def fallback_rewrite_section(section_name, section_text, top_missing_keywords):
    if section_name == "Summary":
        keywords = ", ".join(top_missing_keywords[:4]) if top_missing_keywords else "relevant technologies"
        return (
            f"Motivated and detail-oriented aspiring professional with hands-on experience in academic and personal projects. "
            f"Skilled in {keywords} and committed to building ATS-friendly, role-aligned solutions. "
            f"Eager to contribute technical skills, problem-solving ability, and continuous learning in a growth-oriented environment."
        )

    elif section_name == "Projects":
        keywords = ", ".join(top_missing_keywords[:3]) if top_missing_keywords else "relevant technologies"
        return (
            f"Built impactful academic and personal projects using {keywords}. "
            f"Focused on real-world problem solving, clean implementation, testing, and user-oriented functionality. "
            f"Highlighted features, technologies, and outcomes to better align with target job requirements."
        )

    elif section_name == "Experience":
        keywords = ", ".join(top_missing_keywords[:3]) if top_missing_keywords else "role-relevant tools"
        return (
            f"Contributed to practical development tasks involving {keywords}, including implementation, debugging, testing, and collaboration. "
            f"Demonstrated ability to learn quickly, solve problems, and deliver reliable outcomes in academic or internship environments."
        )

    else:
        keywords = ", ".join(top_missing_keywords[:3]) if top_missing_keywords else "role-relevant skills"
        return (
            f"Improved this section with stronger ATS-friendly phrasing, relevant keywords such as {keywords}, "
            f"and clearer alignment to the target role requirements."
        )
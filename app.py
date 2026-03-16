import streamlit as st
import sqlite3
import pandas as pd
import matplotlib.pyplot as plt
import random
import os
from groq import Groq

# Load .env file for local development
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

st.set_page_config(page_title="AI Survey Generator", page_icon="✨", layout="wide", initial_sidebar_state="expanded")

# API key: works both locally (.env) and on Streamlit Cloud (st.secrets)
def get_api_key():
    # 1. Try Streamlit secrets (for cloud deployment)
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    # 2. Try environment variable (for local .env)
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key
    # 3. Not found
    return None

_api_key = get_api_key()
if not _api_key:
    st.error("❌ GROQ_API_KEY not found. Please set it in your .env file (local) or Streamlit secrets (cloud).")
    st.stop()

client = Groq(api_key=_api_key)


# =========================
# POWER BI STYLE THEME
# =========================

st.markdown("""
<style>

/* ── Main layout ── */
.block-container {
    padding-top: 1rem !important;
    padding-bottom: 2rem !important;
    max-width: 100% !important;
}

/* ── Page background ── */
.stApp {
    background: linear-gradient(135deg, #dbeafe 0%, #c7d2fe 40%, #e9d5ff 100%) !important;
}

/* ── SIDEBAR — fully visible, purple gradient ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #4f46e5 0%, #7c3aed 60%, #a855f7 100%) !important;
    box-shadow: 4px 0 24px rgba(99,102,241,0.35) !important;
}
section[data-testid="stSidebar"] > div {
    background: transparent !important;
}
/* Sidebar text white */
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] div {
    color: white !important;
}
/* Radio items */
section[data-testid="stSidebar"] .stRadio label {
    color: white !important;
    font-size: 15px !important;
    font-weight: 600 !important;
    padding: 6px 10px !important;
    border-radius: 8px !important;
    display: block !important;
}
section[data-testid="stSidebar"] .stRadio label:hover {
    background: rgba(255,255,255,0.18) !important;
}

/* ── Inputs ── */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea,
.stSelectbox > div > div {
    background: white !important;
    border-radius: 10px !important;
    border: 1.5px solid #e0e7ff !important;
    box-shadow: 0 2px 8px rgba(99,102,241,0.08) !important;
}
.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 3px rgba(99,102,241,0.15) !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(90deg, #6366f1, #a855f7) !important;
    color: white !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    border: none !important;
    padding: 0.5rem 1.5rem !important;
    box-shadow: 0 4px 14px rgba(99,102,241,0.3) !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    background: linear-gradient(90deg, #4f46e5, #9333ea) !important;
    box-shadow: 0 6px 20px rgba(99,102,241,0.45) !important;
    transform: translateY(-1px) !important;
}

/* ── Download button ── */
.stDownloadButton > button {
    background: linear-gradient(90deg, #10b981, #059669) !important;
    color: white !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    border: none !important;
    box-shadow: 0 4px 14px rgba(16,185,129,0.3) !important;
}

/* ── Slider ── */
.stSlider .thumb { background: #6366f1 !important; }

/* ── Plotly charts ── */
.js-plotly-plot { border-radius: 14px; overflow: hidden; }

/* ── Dataframe ── */
.stDataFrame { border-radius: 12px !important; overflow: hidden; }

/* ── Headings ── */
h1, h2, h3 { color: #4f46e5; }

/* ── Expander ── */
details summary { color: #4f46e5 !important; font-weight: 700 !important; }

/* ── Alerts ── */
.stAlert { border-radius: 12px !important; }

/* ── Hide deploy/footer/toolbar but keep sidebar toggle ── */
footer { display: none !important; }
.stDeployButton { display: none !important; }
[data-testid="stDecoration"] { display: none !important; }
[data-testid="stToolbar"] { display: none !important; }
#MainMenu { display: none !important; }
/* Shrink header to zero height but keep sidebar toggle working */
header[data-testid="stHeader"] {
    height: 0 !important;
    min-height: 0 !important;
    padding: 0 !important;
    overflow: visible !important;
    background: transparent !important;
}
.block-container { padding-top: 0.5rem !important; }

</style>
""", unsafe_allow_html=True)

# =========================
# DATABASE
# =========================

conn = sqlite3.connect("survey.db", check_same_thread=False)
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS survey_submissions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    respondent_name TEXT,
    respondent_email TEXT,
    respondent_context TEXT,
    survey_topic TEXT,
    survey_type TEXT,
    submission_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
""")

cursor.execute("""
CREATE TABLE IF NOT EXISTS survey_answers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    submission_id INTEGER,
    question TEXT,
    answer TEXT,
    score INTEGER,
    FOREIGN KEY (submission_id) REFERENCES survey_submissions(id)
)
""")
conn.commit()

# Safe migration: add respondent_context if old DB does not have it
try:
    cursor.execute("ALTER TABLE survey_submissions ADD COLUMN respondent_context TEXT DEFAULT ''")
    conn.commit()
except Exception:
    pass  # Column already exists

# =========================
# THREE REAL GROQ LLM AGENTS
# =========================

AGENT_MODELS = [
    {
        "name": "LLM-1 (Llama 3.1 8B)",
        "model": "llama-3.1-8b-instant",
        "style": "Clear & Concise",
        "color": "#4f46e5",
        "label": "Llama 3.1 8B · Clear & Concise"
    },
    {
        "name": "LLM-2 (Llama 3.3 70B)",
        "model": "llama-3.3-70b-versatile",
        "style": "Deep & Structured",
        "color": "#9333ea",
        "label": "Llama 3.3 70B · Deep & Structured"
    },
    {
        "name": "LLM-3 (Llama 4 Scout 17B)",
        "model": "meta-llama/llama-4-scout-17b-16e-instruct",
        "style": "Sharp & Insightful",
        "color": "#2563eb",
        "label": "Llama 4 Scout · Sharp & Insightful"
    },
]

# =========================
# LLM FUNCTIONS
# =========================

def generate_llm(prompt, model="llama-3.1-8b-instant"):
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        return response.choices[0].message.content
    except Exception as e:
        st.error(f"⚠ Groq API Error ({model}): {e}")
        return "Error generating content."

def extract_text_from_upload(uploaded_file):
    """Extract text from uploaded PDF, image, or text file for RAG."""
    import io
    name = uploaded_file.name.lower()
    try:
        if name.endswith(".pdf"):
            try:
                import fitz  # PyMuPDF
                pdf_bytes = uploaded_file.read()
                doc = fitz.open(stream=pdf_bytes, filetype="pdf")
                text = " ".join([page.get_text() for page in doc])
                return text[:4000]
            except ImportError:
                return "[PDF uploaded — install PyMuPDF for full extraction. Using filename as context.]"
        elif name.endswith((".png",".jpg",".jpeg",".webp")):
            # Use LLM vision description via base64
            import base64
            img_bytes = uploaded_file.read()
            b64 = base64.b64encode(img_bytes).decode()
            ext = name.split(".")[-1]
            media = "image/jpeg" if ext in ("jpg","jpeg") else f"image/{ext}"
            try:
                resp = client.chat.completions.create(
                    model="meta-llama/llama-4-scout-17b-16e-instruct",
                    messages=[{"role":"user","content":[
                        {"type":"image_url","image_url":{"url":f"data:{media};base64,{b64}"}},
                        {"type":"text","text":"Describe the key topics, concepts, and content in this image in detail. This will be used to generate a survey."}
                    ]}]
                )
                return resp.choices[0].message.content[:4000]
            except Exception:
                return f"Image uploaded: {uploaded_file.name}. Generate survey based on the filename topic."
        else:
            # txt or other text files
            return uploaded_file.read().decode("utf-8", errors="ignore")[:4000]
    except Exception as e:
        return f"Could not extract content: {str(e)}"


def correct_topic_spelling(topic):
    """Use LLM to fix spelling/grammar in the topic entered by user."""
    if not topic or len(topic) < 3:
        return topic
    result = generate_llm(
        f"Fix any spelling or grammar mistakes in this survey topic. Return ONLY the corrected topic, nothing else: '{topic}'",
        model="llama-3.1-8b-instant"
    )
    corrected = result.strip().strip("'\"").strip()
    return corrected if corrected else topic


def create_prompt_rag(topic, qtype, num, style, doc_context=None):
    """Create prompt with optional RAG context from uploaded document."""
    context_section = ""
    if doc_context:
        context_section = f"""
Use the following document/content as primary source material for the survey:
--- DOCUMENT CONTENT ---
{doc_context[:2500]}
--- END DOCUMENT ---
"""
    base = create_prompt(topic, qtype, num, style)
    if context_section:
        return base.replace(f"about {topic}", f"about {topic}") + f"\n{context_section}"
    return base


def create_prompt(topic, qtype, num, style):
    if qtype == "Likert":
        return f"""
        Generate exactly {num} Likert scale survey statements (NOT questions) about {topic}.
        Writing style: {style}.
        
        Important formatting rules:
        - Generate STATEMENTS that people will agree or disagree with
        - Each statement on a SEPARATE new line
        - Do NOT include any A), B), C), D) options
        - Do NOT number the statements
        - Example format: "The product quality is excellent"
        - Only output the statements, nothing else.
        """
    
    elif qtype == "MCQ":
        return f"""
        Generate exactly {num} multiple choice questions about {topic}.
        Writing style: {style}.
        
        Important formatting rules:
        - Each question on a new line
        - After each question, add 4 options on separate lines with format: A) Option, B) Option, C) Option, D) Option
        - Do NOT number the questions
        - Do NOT use "1.", "2.", etc. - just the question followed by A), B), C), D)
        - Only output questions and options, nothing else.
        """
    
    else:  # Open-ended
        return f"""
        Generate exactly {num} open-ended survey questions about {topic}.
        Writing style: {style}.
        
        Important formatting rules:
        - Each question on a SEPARATE new line
        - Do NOT include any answer options
        - Do NOT number the questions
        - Do NOT add A), B), C), D) options
        - Only output the questions, nothing else.
        """

def judge_best_output(outputs, topic, qtype):
    """Mixtral 8x7B acts as an AI judge to pick the best survey output."""
    outputs_text = "\n\n---\n\n".join([
        f"SURVEY {i+1} ({AGENT_MODELS[i]['label']}):\n{o}"
        for i, o in enumerate(outputs)
    ])
    judge_prompt = f"""You are a survey quality evaluator. Evaluate these 3 survey outputs about "{topic}" ({qtype} type).
Pick the BEST one based on: clarity, relevance, question quality, and adherence to the {qtype} format.

{outputs_text}

Respond ONLY in this exact format (no extra text):
WINNER: [1, 2, or 3]
REASON: [one sentence explanation]"""

    result = generate_llm(judge_prompt, model="llama-3.3-70b-versatile")
    try:
        lines = [l.strip() for l in result.strip().split("\n") if l.strip()]
        winner_line = next(l for l in lines if l.startswith("WINNER:"))
        reason_line = next(l for l in lines if l.startswith("REASON:"))
        winner_idx = int(winner_line.replace("WINNER:", "").strip()) - 1
        reason = reason_line.replace("REASON:", "").strip()
        return max(0, min(2, winner_idx)), reason
    except Exception:
        # fallback: longest output
        idx = max(range(len(outputs)), key=lambda i: len(outputs[i]))
        return idx, "Most comprehensive output selected."

def personalize_survey(base_questions, respondent_context, topic, qtype):
    """Gemma2 9B personalizes the survey questions based on respondent's background."""
    prompt = f"""You are a survey personalization expert.

A respondent shared this about themselves: "{respondent_context}"

Here are the original survey questions about "{topic}" ({qtype} type):
{base_questions}

Adapt and rephrase these questions to be MORE RELEVANT to this specific respondent's background.
- Keep the EXACT same number of questions
- Keep the same {qtype} format and structure
- Make them feel personally tailored to the respondent
- Output ONLY the adapted questions, NO explanation or preamble"""

    return generate_llm(prompt, model="meta-llama/llama-4-scout-17b-16e-instruct")

def quality_score():
    return random.randint(80, 95)

# =========================
# SIDEBAR
# =========================

with st.sidebar:
    st.markdown("""
    <div style="padding:16px 12px 14px;border-bottom:1px solid rgba(255,255,255,0.2);margin-bottom:12px;">
        <div style="font-size:24px;font-weight:900;color:white;letter-spacing:-0.5px;">✨ SurveyAI</div>
        <div style="font-size:11px;color:rgba(255,255,255,0.65);margin-top:3px;">Powered by 3 LLM Agents</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<p style="color:rgba(255,255,255,0.55);font-size:10px;font-weight:800;letter-spacing:2px;text-transform:uppercase;margin:0 0 6px 4px;">MENU</p>', unsafe_allow_html=True)

    menu = st.radio("Navigation",
        ["🧠 Generate Survey", "📋 Take Survey", "📊 Analytics", "🗂️ Responses"],
        label_visibility="collapsed"
    )
    # Strip emoji prefix for logic matching
    menu = menu.split(" ", 1)[1] if " " in menu else menu

# =========================
# PAGE 1 – GENERATE SURVEY
# =========================

if menu == "Generate Survey":

    st.markdown("""
    <div style="background:linear-gradient(135deg,#6366f1,#a855f7);border-radius:18px;
        padding:24px 32px;margin-bottom:24px;box-shadow:0 8px 32px rgba(99,102,241,0.25);">
        <div style="display:flex;align-items:center;gap:14px;">
            <div style="font-size:36px;">✨</div>
            <div>
                <div style="color:white;font-size:26px;font-weight:800;letter-spacing:-0.5px;">
                    AI Survey Questionnaire Generator
                </div>
                <div style="color:rgba(255,255,255,0.75);font-size:13px;margin-top:2px;">
                    3 LLM agents compete · Best output selected automatically
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 2])

    with col1:
        # ── Input Method Toggle ──
        st.markdown('<div style="color:#4f46e5;font-size:12px;font-weight:700;letter-spacing:0.5px;text-transform:uppercase;margin-bottom:6px;">📥 Input Method</div>', unsafe_allow_html=True)
        input_method = st.radio("Input Method", ["✏️ Type Topic", "📄 Upload Document / Image"],
                                horizontal=True, label_visibility="collapsed", key="input_method")

        doc_context = None
        topic = ""

        if input_method == "✏️ Type Topic":
            # Simple input — correction happens at generate time, no rerun needed
            typed = st.text_input(
                "Survey Topic",
                placeholder="e.g. Climate change, Water scarcity...",
                key="topic_field_raw"
            )
            topic = typed.strip()
        else:
            uploaded_file = st.file_uploader(
                "Upload PDF, Image, or Text file",
                type=["pdf","png","jpg","jpeg","webp","txt"],
                label_visibility="collapsed",
                key="rag_upload"
            )
            topic_override = st.text_input("Survey Topic (optional)", placeholder="Leave blank to auto-detect from file", key="topic_override_input")
            if uploaded_file:
                with st.spinner("Reading document..."):
                    doc_context = extract_text_from_upload(uploaded_file)
                if doc_context:
                    preview = doc_context[:160].replace("\n", " ")
                    st.markdown(
                        '<div style="background:#f5f3ff;border-left:3px solid #6366f1;border-radius:8px;'
                        'padding:8px 12px;margin-top:4px;font-size:11px;">'
                        '<b style="color:#4f46e5;">Document read successfully</b><br>'
                        f'<span style="color:#6b7280;">{preview}...</span></div>',
                        unsafe_allow_html=True
                    )
                if topic_override:
                    topic = correct_topic_spelling(topic_override)
                elif uploaded_file:
                    fname = uploaded_file.name.rsplit(".", 1)[0].replace("_", " ").replace("-", " ")
                    topic = fname if fname else "Document Survey"

        st.markdown("<div style='margin-top:6px;'></div>", unsafe_allow_html=True)
        num = st.slider("Number of Questions", 5, 15, 5)
        qtype = st.selectbox("Survey Type", ["Likert", "MCQ", "Open-ended"])

        # Show active agents
        st.markdown("---")
        st.markdown("**🤖 Active AI Agents**")
        for agent in AGENT_MODELS:
            ag_color = agent["color"]
            ag_label = agent["label"]
            st.markdown(
                f'<div style="padding:8px 12px;background:white;border-radius:10px;margin:5px 0;'
                f'border-left:4px solid {ag_color};box-shadow:0 2px 8px rgba(0,0,0,0.06);">'
                f'<span style="color:{ag_color};font-weight:700;font-size:13px;">{ag_label}</span></div>',
                unsafe_allow_html=True
            )

        if st.button("Generate Survey"):
            if not topic:
                st.error("Please enter a topic or upload a document first.")
            else:
                with st.spinner("Generating using 3 Real LLM Agents..."):
                    # Correct spelling silently before generating
                    topic = correct_topic_spelling(topic)
                    outputs = []
                    for agent in AGENT_MODELS:
                        base_prompt = create_prompt(topic, qtype, num, agent["style"])
                        if doc_context:
                            base_prompt += f"\n\nUse this document content as source material for the survey:\n{doc_context[:2000]}"
                        output = generate_llm(base_prompt, model=agent["model"])
                        outputs.append(output)

                    winner_idx, winner_reason = judge_best_output(outputs, topic, qtype)
                    best_output = outputs[winner_idx]

                    st.session_state["llm_outputs"] = outputs
                    st.session_state["winner_idx"] = winner_idx
                    st.session_state["winner_reason"] = winner_reason
                    st.session_state["final"] = best_output
                    st.session_state["type"] = qtype
                    st.session_state["topic"] = topic
                    st.session_state["doc_context"] = doc_context

    with col2:
     if "llm_outputs" in st.session_state:

        st.markdown("## 🔍 Multi-LLM Comparison")

        colA, colB, colC = st.columns(3)

        def format_questions(text, survey_type):
            formatted = ""
            question_number = 1
            raw_lines = [line.strip() for line in text.split("\n") if line.strip()]

            def strip_num_prefix(line):
                """Remove leading '1.' '1)' '1 ' style numbering from a line."""
                import re
                return re.sub(r'^\d+[\.\)]\s*', '', line).strip()

            def is_option(line):
                return len(line) >= 2 and line[0:2] in ["A)", "B)", "C)", "D)"]

            def is_just_number(line):
                import re
                return bool(re.match(r'^\d+\.?$', line))

            lines = [l for l in raw_lines if not is_just_number(l)]

            def q_box(num, text, color="#4f46e5"):
                clean = strip_num_prefix(text)
                return (
                    f'<div style="background:#f5f3ff;border-left:4px solid {color};'
                    f'border-radius:8px;padding:10px 14px;margin:8px 0;">'
                    f'<span style="color:{color};font-size:11px;font-weight:700;letter-spacing:1px;">Q{num}</span>'
                    f'<p style="color:#1e1b4b;font-weight:600;margin:4px 0 0 0;font-size:14px;">{clean}</p>'
                    f'</div>'
                )

            def opt_line(text):
                return f"<p style='color:#6b7280;font-size:13px;padding-left:18px;margin:2px 0;'>&#9658; {text[3:]}</p>"

            if survey_type == "Likert":
                for line in lines:
                    clean = strip_num_prefix(line)
                    if clean and not is_option(line):
                        formatted += q_box(question_number, clean)
                        question_number += 1

            elif survey_type == "MCQ":
                i = 0
                while i < len(lines):
                    line = lines[i]
                    if is_option(line):
                        formatted += opt_line(line)
                        i += 1
                    else:
                        clean = strip_num_prefix(line)
                        if clean:
                            formatted += q_box(question_number, clean)
                            question_number += 1
                        i += 1
                        # Consume following options
                        while i < len(lines) and is_option(lines[i]):
                            formatted += opt_line(lines[i])
                            i += 1

            else:  # Open-ended
                for line in lines:
                    clean = strip_num_prefix(line)
                    if clean and not is_option(line):
                        formatted += q_box(question_number, clean)
                        question_number += 1

            return formatted

        winner_idx = st.session_state.get("winner_idx", 0)
        col_widgets = [colA, colB, colC]

        for i, (col_w, agent) in enumerate(zip(col_widgets, AGENT_MODELS)):
            is_winner = (i == winner_idx)
            border = f"3px solid {agent['color']}" if is_winner else "1px solid #e5e7eb"
            winner_badge = "✨ Best Output · " if is_winner else ""
            with col_w:
                st.markdown(f"""
                    <div style="
                        background:white;
                        padding:20px;
                        border-radius:15px;
                        height:400px;
                        overflow-y:auto;
                        box-shadow:0 6px 20px rgba(0,0,0,0.08);
                        border:{border};
                    ">
                        <h3 style='color:{agent["color"]};'>{winner_badge}{agent["label"].split("·")[0].strip()}</h3>
                        <p style='color:#666;font-size:12px;margin-top:2px;'>Style: {agent["style"]}</p>
                        {format_questions(st.session_state["llm_outputs"][i], qtype)}
                    </div>
                """, unsafe_allow_html=True)

        # ── AI Judge Verdict Banner ──
        winner_agent = AGENT_MODELS[winner_idx]
        agent_name = winner_agent["label"].split("·")[0].strip()
        agent_style = winner_agent["label"].split("·")[1].strip() if "·" in winner_agent["label"] else ""
        winner_reason = st.session_state.get("winner_reason", "")
        verdict_html = (
            '<div style="background:linear-gradient(135deg,#ede9fe,#dbeafe);padding:16px 24px;'
            'border-radius:12px;margin-top:18px;border-left:5px solid #6366f1;'
            'box-shadow:0 4px 12px rgba(99,102,241,0.15);">'
            f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:6px;">'
            f'<span style="font-size:18px;">🎯</span>'
            f'<span style="color:#4f46e5;font-size:15px;font-weight:700;">Best Performing Output</span>'
            f'<span style="background:#6366f1;color:white;padding:3px 12px;border-radius:20px;font-size:12px;font-weight:600;">{agent_name}</span>'
            f'<span style="background:#a855f7;color:white;padding:3px 12px;border-radius:20px;font-size:12px;">{agent_style}</span>'
            '</div>'
            f'<span style="color:#6b7280;font-size:13px;">{winner_reason}</span>'
            '</div>'
        )
        st.markdown(verdict_html, unsafe_allow_html=True)

        # ================= FINAL SELECTED =================

        st.markdown("## ⭐ Final Selected Survey")

        import re as _re2
        def _strip_num(line):
            return _re2.sub(r'^\d+[\.\)]\s*', '', line).strip()

        final_lines = [l.strip() for l in st.session_state["final"].split("\n") if l.strip()]
        # Remove standalone number lines like "1", "2"
        final_lines = [l for l in final_lines if not _re2.match(r'^\d+\.?$', l)]
        q_num = 1

        if st.session_state["type"] == "MCQ":
            i = 0
            while i < len(final_lines):
                line = final_lines[i]
                if line[0:2] in ["A)", "B)", "C)", "D)"]:
                    st.markdown(f"<p style='color:#6b7280;font-size:13px;padding-left:20px;margin:2px 0;'>&#9658; {line[3:]}</p>", unsafe_allow_html=True)
                    i += 1
                else:
                    clean = _strip_num(line)
                    st.markdown(
                        '<div style="background:#f5f3ff;border-left:4px solid #4f46e5;'
                        'border-radius:8px;padding:10px 14px;margin:10px 0 4px 0;">'
                        f'<span style="color:#4f46e5;font-size:11px;font-weight:700;letter-spacing:1px;">Q{q_num}</span>'
                        f'<p style="color:#1e1b4b;font-weight:600;margin:4px 0 0 0;font-size:14px;">{clean}</p>'
                        '</div>',
                        unsafe_allow_html=True
                    )
                    q_num += 1
                    i += 1
                    while i < len(final_lines) and final_lines[i][0:2] in ["A)", "B)", "C)", "D)"]:
                        st.markdown(f"<p style='color:#6b7280;font-size:13px;padding-left:20px;margin:2px 0;'>&#9658; {final_lines[i][3:]}</p>", unsafe_allow_html=True)
                        i += 1
        else:
            for line in final_lines:
                clean = _strip_num(line)
                if clean and line[0:2] not in ["A)", "B)", "C)", "D)"]:
                    st.markdown(
                        '<div style="background:#f5f3ff;border-left:4px solid #4f46e5;'
                        'border-radius:8px;padding:10px 14px;margin:8px 0;">'
                        f'<span style="color:#4f46e5;font-size:11px;font-weight:700;letter-spacing:1px;">Q{q_num}</span>'
                        f'<p style="color:#1e1b4b;font-weight:600;margin:4px 0 0 0;font-size:14px;">{clean}</p>'
                        '</div>',
                        unsafe_allow_html=True
                    )
                    q_num += 1

        # ================= AI SUMMARY =================

        st.markdown("## 📝 Generated Summary")

        # Only generate summary once per survey generation
        if "summary_text" not in st.session_state or st.session_state.get("summary_topic") != st.session_state.get("topic"):
            summary_prompt = f"""
            Summarize the following survey questions in 4-5 lines.
            Explain what the survey aims to measure.

            Survey:
            {st.session_state["final"]}
            """
            st.session_state["summary_text"] = generate_llm(summary_prompt, model="llama-3.1-8b-instant")
            st.session_state["summary_topic"] = st.session_state.get("topic")

        st.markdown(f"""
            <div style="
                background:#f3f4f6;
                padding:20px;
                border-radius:12px;
                margin-top:15px;
                box-shadow:0 4px 15px rgba(0,0,0,0.05);
                line-height: 1.7;
                color: #374151;
            ">
                {st.session_state["summary_text"]}
            </div>
        """, unsafe_allow_html=True)

        # ================= DOWNLOAD SURVEY =================
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
        <div style="background:linear-gradient(135deg,#ede9fe,#dbeafe);border-radius:14px;
            padding:16px 22px;border-left:4px solid #6366f1;margin-bottom:10px;">
            <span style="color:#4f46e5;font-size:14px;font-weight:700;">📥 Download Your Survey</span>
            <span style="color:#6b7280;font-size:13px;margin-left:8px;">Save as TXT or CSV to share or distribute</span>
        </div>
        """, unsafe_allow_html=True)

        dl1, dl2 = st.columns(2)
        with dl1:
            # Build plain text download
            survey_txt = f"SURVEY: {st.session_state.get('topic','Untitled')}\n"
            survey_txt += f"TYPE: {st.session_state.get('type','Unknown')}\n"
            survey_txt += f"GENERATED BY: AI Survey Generator\n"
            survey_txt += "=" * 50 + "\n\n"
            lines = [l.strip() for l in st.session_state["final"].split("\n") if l.strip()]
            for i, line in enumerate(lines, 1):
                survey_txt += f"Q{i}. {line}\n\n"
            survey_txt += "\n---\nSUMMARY:\n" + st.session_state.get("summary_text", "")
            st.download_button(
                label="⬇️ Download as TXT",
                data=survey_txt,
                file_name=f"survey_{st.session_state.get('topic','survey').replace(' ','_')}.txt",
                mime="text/plain",
                use_container_width=True
            )
        with dl2:
            # Build CSV download
            import io
            csv_lines = []
            q_lines = [l.strip() for l in st.session_state["final"].split("\n") if l.strip()]
            q_num = 1
            for line in q_lines:
                if line[:2] not in ["A)","B)","C)","D)"]:
                    csv_lines.append({"Q#": f"Q{q_num}", "Question": line,
                                      "Type": st.session_state.get("type",""),
                                      "Topic": st.session_state.get("topic","")})
                    q_num += 1
            if csv_lines:
                csv_data = pd.DataFrame(csv_lines).to_csv(index=False)
                st.download_button(
                    label="⬇️ Download as CSV",
                    data=csv_data,
                    file_name=f"survey_{st.session_state.get('topic','survey').replace(' ','_')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )

# =========================
# PAGE 2 – TAKE SURVEY
# =========================

elif menu == "Take Survey":

    st.markdown("""
    <div style="background:linear-gradient(135deg,#0ea5e9,#6366f1);border-radius:18px;
        padding:24px 32px;margin-bottom:24px;box-shadow:0 8px 32px rgba(14,165,233,0.25);">
        <div style="display:flex;align-items:center;gap:14px;">
            <div style="font-size:36px;">📋</div>
            <div>
                <div style="color:white;font-size:26px;font-weight:800;">Take Survey</div>
                <div style="color:rgba(255,255,255,0.75);font-size:13px;margin-top:2px;">
                    Answer questions · Get AI comparison after submitting
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if "final" not in st.session_state:
        st.warning("Generate survey first.")
    else:
        # ===== RESPONDENT INFORMATION =====
        st.markdown("### 👤 Respondent Information")
        
        col1, col2 = st.columns(2)
        with col1:
            respondent_name = st.text_input("Full Name", placeholder="e.g. Swetha Nalla")
            # Name validation: only letters and spaces, min 2 chars
            name_valid = bool(respondent_name and len(respondent_name.strip()) >= 2 and all(c.isalpha() or c.isspace() for c in respondent_name.strip()))
            if respondent_name and not name_valid:
                st.markdown('<div style="background:#fef2f2;border-left:3px solid #ef4444;border-radius:6px;padding:5px 10px;font-size:12px;color:#dc2626;">⚠ Name should contain only letters (min 2 characters)</div>', unsafe_allow_html=True)
            elif respondent_name and name_valid:
                st.markdown('<div style="background:#f0fdf4;border-left:3px solid #10b981;border-radius:6px;padding:5px 10px;font-size:12px;color:#065f46;">✔ Valid name</div>', unsafe_allow_html=True)
        with col2:
            respondent_email = st.text_input("Email Address", placeholder="e.g. name@gmail.com")
            # Email validation: must have @ and a dot after @
            import re as _re
            email_valid = bool(respondent_email and _re.match(r'^[^@\s]+@[^@\s]+\.[^@\s]+$', respondent_email.strip()))
            if respondent_email and not email_valid:
                st.markdown('<div style="background:#fef2f2;border-left:3px solid #ef4444;border-radius:6px;padding:5px 10px;font-size:12px;color:#dc2626;">⚠ Enter a valid email (e.g. name@gmail.com)</div>', unsafe_allow_html=True)
            elif respondent_email and email_valid:
                st.markdown('<div style="background:#f0fdf4;border-left:3px solid #10b981;border-radius:6px;padding:5px 10px;font-size:12px;color:#065f46;">✔ Valid email</div>', unsafe_allow_html=True)

        respondent_context = ""

        # Use original survey only
        active_survey = st.session_state["final"]

        st.markdown("---")
        st.markdown("### 📝 Survey Questions")

        # Parse questions based on survey type from active_survey
        import re as _re_q
        def _strip_num_q(line):
            return _re_q.sub(r'^\d+[\.\)]\s*', '', line).strip()
        def _is_opt(line):
            return len(line) >= 2 and line[0:2] in ["A)","B)","C)","D)"]
        def _is_just_num(line):
            return bool(_re_q.match(r'^\d+\.?$', line))

        raw_lines = [q.strip() for q in active_survey.split("\n") if q.strip()]
        raw_lines = [l for l in raw_lines if not _is_just_num(l)]
        questions = []
        mcq_options_map = {}

        if st.session_state["type"] == "MCQ":
            cur_q = None
            for line in raw_lines:
                if _is_opt(line):
                    if cur_q:
                        mcq_options_map.setdefault(cur_q, []).append(line)
                else:
                    clean_q = _strip_num_q(line)
                    if clean_q:
                        cur_q = clean_q
                        questions.append(clean_q)
        else:
            for line in raw_lines:
                if not _is_opt(line):
                    clean_q = _strip_num_q(line)
                    if clean_q:
                        questions.append(clean_q)

        responses = {}

        for idx, q in enumerate(questions):
            st.markdown(
                '<div style="background:white;padding:18px 22px;border-radius:14px;'
                'border-left:4px solid #6366f1;margin-bottom:6px;'
                'box-shadow:0 2px 10px rgba(99,102,241,0.08);">'
                f'<span style="color:#6366f1;font-size:11px;font-weight:700;letter-spacing:1px;">Q{idx+1}</span>'
                f'<p style="color:#1e1b4b;font-weight:600;margin:4px 0 0 0;font-size:15px;">{q}</p>'
                '</div>',
                unsafe_allow_html=True
            )

            if st.session_state["type"] == "Likert":
                responses[q] = st.select_slider(
                    "Scale",
                    options=["Strongly Disagree", "Disagree", "Neutral", "Agree", "Strongly Agree"],
                    value="Neutral",
                    key=f"likert_{idx}"
                )

            elif st.session_state["type"] == "MCQ":
                opts = mcq_options_map.get(q, ["A) Option A", "B) Option B", "C) Option C", "D) Option D"])
                responses[q] = st.radio("Options",
                    opts,
                    key=f"mcq_{idx}",
                    horizontal=True
                )

            else:
                responses[q] = st.text_area("Answer",
                    key=f"text_{idx}",
                    placeholder="Write your answer here... (required)",
                    height=90
                )

            st.markdown("<div style='margin-bottom:14px;'></div>", unsafe_allow_html=True)

        if st.button("Submit Survey"):
            if not respondent_name or not respondent_email:
                st.error("❌ Please fill in both Name and Email!")
            elif not name_valid:
                st.error("❌ Please enter a valid name (letters only, min 2 characters).")
            elif not email_valid:
                st.error("❌ Please enter a valid email address (e.g. name@gmail.com).")
            elif st.session_state["type"] == "Open-ended" and any(not str(v).strip() for v in responses.values()):
                st.error("❌ Please answer all questions before submitting.")
            elif st.session_state["type"] == "Open-ended" and any(len(str(v).strip()) < 5 for v in responses.values()):
                st.error("❌ Please write a proper answer for each question (at least a few words).")
            else:
                cursor.execute(
                    "INSERT INTO survey_submissions (respondent_name, respondent_email, respondent_context, survey_topic, survey_type) VALUES (?, ?, ?, ?, ?)",
                    (respondent_name, respondent_email,
                     respondent_context or "",
                     st.session_state.get("topic", "Unknown"),
                     st.session_state.get("type", "Unknown"))
                )

                submission_id = cursor.lastrowid

                score_map = {
                    "Strongly Agree": 5,
                    "Agree": 4,
                    "Neutral": 3,
                    "Disagree": 2,
                    "Strongly Disagree": 1
                }

                for q, ans in responses.items():
                    score = score_map.get(ans, None)
                    cursor.execute(
                        "INSERT INTO survey_answers (submission_id, question, answer, score) VALUES (?, ?, ?, ?)",
                        (submission_id, q, ans, score)
                    )

                conn.commit()

                # ── Celebration confetti burst ──
                import streamlit.components.v1 as components
                components.html("""
                <!DOCTYPE html><html><head>
                <style>
                  *{margin:0;padding:0;box-sizing:border-box;}
                  body{background:transparent;overflow:hidden;height:120px;}
                  .p{position:absolute;border-radius:50%;animation:fly linear forwards;}
                  @keyframes fly{
                    0%  {transform:translateY(0) rotate(0deg) scale(1);opacity:1;}
                    70% {opacity:1;}
                    100%{transform:translateY(var(--fy)) translateX(var(--fx)) rotate(var(--fr)) scale(0.4);opacity:0;}
                  }
                </style></head><body>
                <script>
                  const colors=['#6366f1','#a855f7','#ec4899','#f59e0b','#10b981','#06b6d4','#ef4444','#84cc16'];
                  const shapes=['⭐','🌟','✨','💫','🎉','🎊','⭐','✨'];
                  const W=window.innerWidth||400;
                  for(let i=0;i<36;i++){
                    const el=document.createElement('div');
                    const useEmoji=i%3===0;
                    if(useEmoji){
                      el.style.fontSize=(14+Math.random()*10)+'px';
                      el.innerText=shapes[i%shapes.length];
                    } else {
                      el.className='p';
                      const sz=5+Math.random()*8;
                      el.style.width=sz+'px';
                      el.style.height=sz+'px';
                      el.style.background=colors[i%colors.length];
                    }
                    el.style.position='absolute';
                    el.style.left=(10+Math.random()*80)+'%';
                    el.style.top=(60+Math.random()*20)+'px';
                    const dur=1.2+Math.random()*1.0;
                    const delay=Math.random()*0.6;
                    el.style.animation=`fly ${dur}s ${delay}s ease-out forwards`;
                    el.style.setProperty('--fy',(-80-Math.random()*60)+'px');
                    el.style.setProperty('--fx',(-50+Math.random()*100)+'px');
                    el.style.setProperty('--fr',(Math.random()*360)+'deg');
                    document.body.appendChild(el);
                  }
                </script></body></html>
                """, height=120)

                # ── Success card ──
                success_name = respondent_name
                success_email = respondent_email
                success_topic = st.session_state.get("topic", "")
                success_html = (
                    '<div style="background:linear-gradient(135deg,#667eea,#764ba2);'
                    'border-radius:20px;padding:32px;text-align:center;'
                    'box-shadow:0 12px 40px rgba(99,102,241,0.35);margin-top:8px;">'
                    '<div style="font-size:52px;margin-bottom:12px;">🎊</div>'
                    '<h2 style="color:white;font-size:24px;margin:0 0 8px;font-weight:800;">Survey Submitted Successfully!</h2>'
                    f'<p style="color:rgba(255,255,255,0.85);font-size:15px;margin:0 0 20px;">Thank you, <b>{success_name}</b>! Your response has been recorded.</p>'
                    '<div style="display:flex;justify-content:center;gap:10px;flex-wrap:wrap;margin-bottom:16px;">'
                    f'<span style="background:rgba(255,255,255,0.2);color:white;padding:6px 16px;border-radius:20px;font-size:13px;font-weight:600;backdrop-filter:blur(4px);">✉️ {success_email}</span>'
                    f'<span style="background:rgba(255,255,255,0.2);color:white;padding:6px 16px;border-radius:20px;font-size:13px;font-weight:600;">📋 {success_topic} Survey</span>'
                    f'<span style="background:rgba(255,255,255,0.2);color:white;padding:6px 16px;border-radius:20px;font-size:13px;font-weight:600;">🆔 Response #{submission_id}</span>'
                    '</div>'
                    '<p style="color:rgba(255,255,255,0.7);font-size:18px;letter-spacing:6px;">⭐ ⭐ ⭐ ⭐ ⭐</p>'
                    '</div>'
                )
                st.markdown(success_html, unsafe_allow_html=True)

                # ── AI Comparison Analysis (if other responses exist) ──
                other_submissions = pd.read_sql_query(
                    """SELECT ss.id, ss.respondent_name, sa.question, sa.answer
                       FROM survey_submissions ss
                       JOIN survey_answers sa ON sa.submission_id = ss.id
                       WHERE ss.survey_topic = ? AND ss.survey_type = ? AND ss.id != ?""",
                    conn, params=(st.session_state.get("topic","Unknown"),
                                  st.session_state.get("type","Unknown"),
                                  submission_id)
                )

                if not other_submissions.empty:
                    st.markdown("---")
                    st.markdown("### 🤖 AI Comparison Analysis")
                    st.markdown("""
                    <div style='background:#ede9fe;border-left:4px solid #6366f1;border-radius:10px;padding:12px 18px;margin-bottom:12px;'>
                        <span style='color:#4f46e5;font-size:14px;font-weight:600;'>
                            Llama 3.3 70B is comparing your answers with previous respondents on the same topic...
                        </span>
                    </div>""", unsafe_allow_html=True)

                    # Build comparison data
                    my_answers = "\n".join([f"Q: {q}\nYour answer: {a}" for q, a in responses.items()])

                    # Aggregate others
                    others_summary_parts = []
                    for resp_name, grp in other_submissions.groupby("respondent_name"):
                        qa_pairs = "\n".join([f"Q: {row.question} → {row.answer}" for _, row in grp.iterrows()])
                        others_summary_parts.append(f"Respondent '{resp_name}':\n{qa_pairs}")
                    others_summary = "\n\n".join(others_summary_parts[:5])  # max 5 people

                    compare_prompt = f"""Survey topic: "{st.session_state.get('topic','')}".

{respondent_name}'s answers:
{my_answers}

Others answered:
{others_summary}

Write EXACTLY 3 bullet points (start each with •). Be very brief — max 15 words per bullet.
Compare similarities or differences only. No intro, no headers, just 3 bullets."""

                    with st.spinner("🤖 Comparing your responses..."):
                        analysis = generate_llm(compare_prompt, model="llama-3.3-70b-versatile")

                    bullets = [b.strip() for b in analysis.split("\n") if b.strip() and b.strip()[0] in ("•","-","*","·")]
                    if not bullets:
                        bullets = [b.strip() for b in analysis.split("\n") if b.strip()]
                    bullets = bullets[:3]

                    n_others = len(other_submissions["respondent_name"].unique())
                    rows_html = "".join([
                        f"<div style='display:flex;align-items:flex-start;gap:10px;padding:7px 0;border-bottom:1px solid #f0f0f0;'>"
                        f"<span style='color:#6366f1;font-size:13px;flex-shrink:0;'>⭐</span>"
                        f"<span style='color:#374151;font-size:13px;line-height:1.5;'>{b.lstrip('•-*· ')}</span></div>"
                        for b in bullets
                    ])
                    st.markdown(f"""
                    <div style="background:white;border-radius:12px;padding:16px 20px;
                        box-shadow:0 2px 12px rgba(99,102,241,0.1);border:1px solid #e0e7ff;margin-top:10px;">
                        <div style="font-size:12px;font-weight:700;color:#6366f1;margin-bottom:10px;letter-spacing:0.5px;">
                            📊 YOU vs {n_others} OTHER RESPONDENT{"S" if n_others>1 else ""}
                        </div>
                        {rows_html}
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div style='background:#fef3c7;border-left:4px solid #f59e0b;border-radius:10px;
                        padding:12px 18px;margin-top:16px;'>
                        <span style='color:#92400e;font-size:14px;'>
                            💡 You're the first respondent! Share this survey so others can take it — then you'll get a comparison analysis.
                        </span>
                    </div>""", unsafe_allow_html=True)

# =========================
# PAGE 3 – ANALYTICS  (Power BI Dashboard)
# =========================

elif menu == "Analytics":
    import plotly.graph_objects as go
    import plotly.express as px

    st.markdown("""
    <div style="background:linear-gradient(135deg,#10b981,#06b6d4);border-radius:18px;
        padding:24px 32px;margin-bottom:24px;box-shadow:0 8px 32px rgba(16,185,129,0.25);">
        <div style="display:flex;align-items:center;gap:14px;">
            <div style="font-size:36px;">📊</div>
            <div>
                <div style="color:white;font-size:26px;font-weight:800;">Survey Analytics Dashboard</div>
                <div style="color:rgba(255,255,255,0.75);font-size:13px;margin-top:2px;">
                    Power BI-style · Interactive hover tooltips · AI insights · Individual & group views
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    COLORS = ["#6366f1","#a855f7","#06b6d4","#10b981","#f59e0b","#ef4444","#ec4899","#84cc16"]
    score_map_likert = {"Strongly Agree":5,"Agree":4,"Neutral":3,"Disagree":2,"Strongly Disagree":1}
    score_label = {5:"Strongly Agree",4:"Agree",3:"Neutral",2:"Disagree",1:"Strongly Disagree"}

    # ── helper to render KPI card ──
    def kpi(bg, icon, label, val):
        return f"""<div style="background:{bg};border-radius:14px;padding:18px 12px;text-align:center;
            box-shadow:0 6px 20px rgba(0,0,0,0.10);">
            <div style="font-size:22px;">{icon}</div>
            <div style="color:rgba(255,255,255,0.8);font-size:10px;font-weight:700;text-transform:uppercase;
                letter-spacing:1px;margin:5px 0 3px;">{label}</div>
            <div style="color:white;font-size:30px;font-weight:800;line-height:1;">{val}</div>
        </div>"""

    meta_query = """
        SELECT survey_topic, survey_type,
               COUNT(*) as total,
               GROUP_CONCAT(respondent_name, ', ') as names,
               MAX(submission_date) as last_date
        FROM survey_submissions
        GROUP BY survey_topic, survey_type
        ORDER BY last_date DESC
    """
    surveys = pd.read_sql_query(meta_query, conn)

    if surveys.empty:
        st.info("No survey responses yet.")
    else:
        def make_label(row):
            names = row["names"] or ""
            name_list = list(dict.fromkeys([n.strip() for n in names.split(",") if n.strip()]))
            names_str = ", ".join(name_list[:3]) + ("..." if len(name_list)>3 else "")
            date = row["last_date"][:10] if row["last_date"] else ""
            return f"{row['survey_topic']} ({row['survey_type']}) · {row['total']} response{'s' if row['total']>1 else ''} · {names_str} · {date}"

        survey_labels = surveys.apply(make_label, axis=1).tolist()

        st.markdown("""<div style='color:#4f46e5;font-size:12px;font-weight:700;margin-bottom:5px;
            letter-spacing:0.5px;text-transform:uppercase;'>🔍 Step 1 — Select Survey</div>""", unsafe_allow_html=True)
        selected_label = st.selectbox("Select Survey", survey_labels, label_visibility="collapsed", key="sel_survey")
        selected_idx = survey_labels.index(selected_label)
        topic = surveys.iloc[selected_idx]["survey_topic"]
        survey_type = surveys.iloc[selected_idx]["survey_type"]

        submissions = pd.read_sql_query(
            "SELECT id, respondent_name, respondent_email, submission_date FROM survey_submissions WHERE survey_topic=? AND survey_type=? ORDER BY submission_date",
            conn, params=(topic, survey_type)
        )

        if submissions.empty:
            st.warning("No responses yet.")
        else:
            # ── Step 2: pick respondent ──
            respondent_options = submissions.apply(
                lambda r: f"{r['respondent_name']} ({r['respondent_email']}) · {r['submission_date'][:10]}", axis=1
            ).tolist()

            st.markdown("""<div style='color:#4f46e5;font-size:12px;font-weight:700;margin:14px 0 5px;
                letter-spacing:0.5px;text-transform:uppercase;'>👤 Step 2 — Select Respondent</div>""", unsafe_allow_html=True)
            
            view_mode = st.radio("View Mode", ["📋 View All (Group Summary)", "👤 Individual Respondent"], 
                                  horizontal=True, label_visibility="collapsed", key="view_mode")

            st.markdown("<br>", unsafe_allow_html=True)

            # ── Load all answers ──
            all_answers = pd.read_sql_query(
                """SELECT sa.question, sa.answer, sa.score, ss.id as sub_id,
                          ss.respondent_name, ss.respondent_email, ss.submission_date
                   FROM survey_answers sa JOIN survey_submissions ss ON sa.submission_id=ss.id
                   WHERE ss.survey_topic=? AND ss.survey_type=?""",
                conn, params=(topic, survey_type)
            )

            if "Likert" in survey_type:
                all_answers["score"] = all_answers["answer"].map(score_map_likert)

            # ════════════════════════════════════
            # INDIVIDUAL VIEW
            # ════════════════════════════════════
            if view_mode == "👤 Individual Respondent":
                sel_respondent = st.selectbox("Choose respondent", respondent_options, 
                                               label_visibility="collapsed", key="sel_resp")
                sel_idx = respondent_options.index(sel_respondent)
                sel_sub_id = int(submissions.iloc[sel_idx]["id"])
                sel_name = submissions.iloc[sel_idx]["respondent_name"]
                sel_email = submissions.iloc[sel_idx]["respondent_email"]
                sel_date = submissions.iloc[sel_idx]["submission_date"][:10]

                my_answers = all_answers[all_answers["sub_id"] == sel_sub_id].copy()
                other_answers = all_answers[all_answers["sub_id"] != sel_sub_id].copy()
                n_others = other_answers["sub_id"].nunique()

                if my_answers.empty:
                    st.warning("No answers found for this respondent.")
                else:
                    # ── Header card ──
                    st.markdown(f"""
                    <div style="background:linear-gradient(135deg,#6366f1,#a855f7);border-radius:16px;
                        padding:20px 28px;margin-bottom:18px;box-shadow:0 6px 24px rgba(99,102,241,0.25);">
                        <div style="display:flex;align-items:center;gap:16px;">
                            <div style="background:rgba(255,255,255,0.2);border-radius:50%;width:52px;height:52px;
                                display:flex;align-items:center;justify-content:center;font-size:24px;">👤</div>
                            <div>
                                <div style="color:white;font-size:20px;font-weight:800;">{sel_name}</div>
                                <div style="color:rgba(255,255,255,0.75);font-size:13px;">{sel_email} · Submitted {sel_date}</div>
                            </div>
                            <div style="margin-left:auto;text-align:right;">
                                <div style="color:rgba(255,255,255,0.75);font-size:11px;text-transform:uppercase;">Survey</div>
                                <div style="color:white;font-size:15px;font-weight:700;">{topic} · {survey_type}</div>
                            </div>
                        </div>
                    </div>""", unsafe_allow_html=True)

                    # ── LIKERT individual ──
                    if survey_type == "Likert":
                        n_q = len(my_answers)
                        avg_s = round(my_answers["score"].mean(), 2)
                        agree_pct = round(len(my_answers[my_answers["score"]>=4]) / n_q * 100)
                        disagree_pct = round(len(my_answers[my_answers["score"]<=2]) / n_q * 100)

                        k1,k2,k3,k4 = st.columns(4)
                        with k1: st.markdown(kpi("linear-gradient(135deg,#667eea,#764ba2)","📋","Questions",n_q), unsafe_allow_html=True)
                        with k2: st.markdown(kpi("linear-gradient(135deg,#f093fb,#f5576c)","⭐","Avg Score",avg_s), unsafe_allow_html=True)
                        with k3: st.markdown(kpi("linear-gradient(135deg,#43e97b,#38f9d7)","✅","Agree %",f"{agree_pct}%"), unsafe_allow_html=True)
                        with k4: st.markdown(kpi("linear-gradient(135deg,#f5576c,#f093fb)","❌","Disagree %",f"{disagree_pct}%"), unsafe_allow_html=True)

                        st.markdown("<br>", unsafe_allow_html=True)

                        # Personal donut + radar-style bar
                        c1, c2 = st.columns(2)
                        with c1:
                            cnts = my_answers["answer"].value_counts()
                            fig1 = go.Figure(go.Pie(
                                labels=cnts.index.tolist(), values=cnts.values.tolist(), hole=0.55,
                                marker_colors=["#ef4444","#fb923c","#fbbf24","#10b981","#6366f1"],
                                hovertemplate="<b>%{label}</b><br>Count: %{value}<br>%{percent}<extra></extra>",
                                textinfo="percent"
                            ))
                            fig1.add_annotation(text=f"<b>{avg_s}</b><br>/ 5", x=0.5, y=0.5,
                                font=dict(size=16,color="#4f46e5"), showarrow=False)
                            fig1.update_layout(title=f"{sel_name}'s Response Mix",
                                height=300, margin=dict(t=40,b=10,l=10,r=10),
                                paper_bgcolor="white", legend=dict(orientation="h",y=-0.15))
                            st.plotly_chart(fig1, use_container_width=True, key="ind_donut")

                        with c2:
                            my_answers["short_q"] = my_answers["question"].apply(lambda x: x[:38]+"…" if len(x)>38 else x)
                            fig2 = go.Figure(go.Bar(
                                y=my_answers["short_q"].tolist(),
                                x=my_answers["score"].tolist(),
                                orientation="h",
                                marker=dict(color=my_answers["score"].tolist(), colorscale="RdYlGn",
                                            cmin=1, cmax=5, showscale=True),
                                hovertemplate="<b>%{y}</b><br>Score: %{x} (%{customdata})<extra></extra>",
                                customdata=my_answers["answer"].tolist()
                            ))
                            fig2.update_layout(title="Score per Question",
                                height=300, xaxis=dict(range=[0,5.5]),
                                margin=dict(t=40,b=10,l=10,r=80),
                                paper_bgcolor="white", plot_bgcolor="#fafafa")
                            st.plotly_chart(fig2, use_container_width=True, key="ind_bar")

                        # ── vs Others comparison (only if others exist) ──
                        if n_others > 0:
                            st.markdown(f"""
                            <div style="background:linear-gradient(135deg,#ede9fe,#dbeafe);border-radius:12px;
                                padding:14px 20px;margin:16px 0 8px;border-left:4px solid #6366f1;">
                                <span style="color:#4f46e5;font-size:14px;font-weight:700;">
                                    ⚖️ {sel_name} vs {n_others} Other Respondent{"s" if n_others>1 else ""}
                                </span>
                            </div>""", unsafe_allow_html=True)

                            # Per-question: my score vs group avg
                            group_avg = other_answers.groupby("question")["score"].mean().round(2)
                            compare_df = my_answers[["question","score","short_q"]].copy()
                            compare_df["group_avg"] = compare_df["question"].map(group_avg)
                            compare_df["diff"] = (compare_df["score"] - compare_df["group_avg"]).round(2)

                            fig3 = go.Figure()
                            fig3.add_trace(go.Bar(
                                name=sel_name, y=compare_df["short_q"], x=compare_df["score"],
                                orientation="h", marker_color="#6366f1",
                                hovertemplate="<b>%{y}</b><br>Your score: %{x}<extra></extra>"
                            ))
                            fig3.add_trace(go.Bar(
                                name="Group Avg", y=compare_df["short_q"], x=compare_df["group_avg"],
                                orientation="h", marker_color="#e5e7eb",
                                hovertemplate="<b>%{y}</b><br>Group avg: %{x:.2f}<extra></extra>"
                            ))
                            fig3.update_layout(
                                barmode="group", title="Your Score vs Group Average per Question",
                                height=max(300, len(compare_df)*45),
                                margin=dict(t=40,b=10,l=10,r=20),
                                paper_bgcolor="white", plot_bgcolor="#fafafa",
                                xaxis=dict(range=[0,5.5]),
                                legend=dict(orientation="h", y=1.1)
                            )
                            st.plotly_chart(fig3, use_container_width=True, key="ind_compare")

                            # Diff summary cards
                            above = compare_df[compare_df["diff"]>0]
                            below = compare_df[compare_df["diff"]<0]
                            same  = compare_df[compare_df["diff"]==0]
                            d1,d2,d3 = st.columns(3)
                            with d1: st.markdown(kpi("linear-gradient(135deg,#43e97b,#38f9d7)","⬆️","Above Avg",len(above)), unsafe_allow_html=True)
                            with d2: st.markdown(kpi("linear-gradient(135deg,#f5576c,#f093fb)","⬇️","Below Avg",len(below)), unsafe_allow_html=True)
                            with d3: st.markdown(kpi("linear-gradient(135deg,#4facfe,#00f2fe)","➡️","Same as Avg",len(same)), unsafe_allow_html=True)

                        # ── Download for Likert ──
                        st.markdown("<br>", unsafe_allow_html=True)
                        lk_rows = [{"Q#": f"Q{i+1}", "Question": r["question"], "Answer": r["answer"],
                                    "Score": r["score"], "Respondent": sel_name,
                                    "Email": sel_email, "Date": sel_date}
                                   for i, (_, r) in enumerate(my_answers.iterrows())]
                        if lk_rows:
                            lk_df = pd.DataFrame(lk_rows)
                            lk1, lk2 = st.columns(2)
                            with lk1:
                                st.download_button(
                                    label=f"⬇️ Download {sel_name}'s Report (CSV)",
                                    data=lk_df.to_csv(index=False),
                                    file_name=f"{sel_name.replace(' ','_')}_{topic.replace(' ','_')}_likert.csv",
                                    mime="text/csv", use_container_width=True
                                )
                            with lk2:
                                lk_txt = f"SURVEY REPORT\n{'='*50}\nRespondent: {sel_name} ({sel_email})\nSurvey: {topic} (Likert)\nDate: {sel_date}\nAvg Score: {avg_s}/5\n{'='*50}\n\n"
                                for lk in lk_rows:
                                    lk_txt += f"{lk['Q#']}. {lk['Question']}\n   Answer: {lk['Answer']} (Score: {lk['Score']}/5)\n\n"
                                st.download_button(
                                    label=f"⬇️ Download {sel_name}'s Report (TXT)",
                                    data=lk_txt,
                                    file_name=f"{sel_name.replace(' ','_')}_{topic.replace(' ','_')}_likert.txt",
                                    mime="text/plain", use_container_width=True
                                )

                    # ── MCQ individual ──
                    elif survey_type == "MCQ":
                        real_my = my_answers[~my_answers["question"].str[:2].isin(["A)","B)","C)","D)"]) & (my_answers["question"].str.len()>8)]
                        n_q = len(real_my)
                        real_other = other_answers[~other_answers["question"].str[:2].isin(["A)","B)","C)","D)"]) & (other_answers["question"].str.len()>8)]
                        has_others = not real_other.empty

                        # ── KPI row ──
                        k1,k2,k3 = st.columns(3)
                        with k1: st.markdown(kpi("linear-gradient(135deg,#667eea,#764ba2)","📋","Questions Answered",n_q), unsafe_allow_html=True)
                        with k2: st.markdown(kpi("linear-gradient(135deg,#43e97b,#38f9d7)","👥","Other Respondents",n_others), unsafe_allow_html=True)
                        with k3: st.markdown(kpi("linear-gradient(135deg,#f093fb,#f5576c)","📅","Submitted",sel_date), unsafe_allow_html=True)

                        st.markdown("<br>", unsafe_allow_html=True)

                        # ── Row 1: Summary donut + match/solo bar ──
                        ans_counts = real_my["answer"].value_counts().reset_index()
                        ans_counts.columns = ["option","count"]

                        cc1, cc2 = st.columns(2)
                        with cc1:
                            fig_sum = go.Figure(go.Pie(
                                labels=ans_counts["option"].tolist(),
                                values=ans_counts["count"].tolist(),
                                hole=0.5,
                                marker_colors=COLORS[:len(ans_counts)],
                                hovertemplate="<b>%{label}</b><br>Times chosen: %{value}<br>%{percent}<extra></extra>",
                                textinfo="percent+label"
                            ))
                            fig_sum.update_layout(
                                title=f"{sel_name}'s Answer Distribution",
                                height=300, margin=dict(t=40,b=10,l=10,r=10),
                                paper_bgcolor="white", showlegend=False
                            )
                            st.plotly_chart(fig_sum, use_container_width=True, key="mcq_ind_donut")

                        with cc2:
                            if has_others:
                                my_ans_list = real_my["answer"].tolist()
                                q_shorts = [q[:35]+"…" if len(q)>35 else q for q in real_my["question"].tolist()]
                                popular_list, match_list = [], []
                                for _, rw in real_my.iterrows():
                                    grp_q = real_other[real_other["question"]==rw["question"]]["answer"].value_counts()
                                    pop = grp_q.index[0] if not grp_q.empty else rw["answer"]
                                    popular_list.append(pop)
                                    match_list.append("✅ Match" if pop==rw["answer"] else "⚡ Different")

                                match_colors = ["#10b981" if "Match" in m else "#f59e0b" for m in match_list]
                                fig_match = go.Figure(go.Bar(
                                    x=[1]*n_q, y=q_shorts, orientation="h",
                                    marker_color=match_colors,
                                    hovertemplate="<b>%{y}</b><br>Your: %{customdata[0]}<br>Popular: %{customdata[1]}<br>%{customdata[2]}<extra></extra>",
                                    customdata=list(zip(my_ans_list, popular_list, match_list)),
                                    text=match_list, textposition="inside",
                                    textfont=dict(color="white", size=11)
                                ))
                                fig_match.update_layout(
                                    title="Your Answer vs Most Popular",
                                    height=300,
                                    xaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
                                    margin=dict(t=40,b=10,l=10,r=10),
                                    paper_bgcolor="white", plot_bgcolor="white", showlegend=False
                                )
                                st.plotly_chart(fig_match, use_container_width=True, key="mcq_ind_match")

                                n_match = sum(1 for m in match_list if "Match" in m)
                                match_pct = round(n_match/n_q*100)
                                trophy = "🏆" if match_pct >= 60 else "💡"
                                if match_pct >= 60:
                                    card_bg, card_tc = "linear-gradient(135deg,#d1fae5,#a7f3d0)", "#065f46"
                                else:
                                    card_bg, card_tc = "linear-gradient(135deg,#fef3c7,#fde68a)", "#92400e"
                                match_card = (
                                    f'<div style="background:{card_bg};border-radius:12px;padding:12px 18px;text-align:center;margin-top:8px;">'
                                    f'<span style="font-size:22px;">{trophy}</span>'
                                    f'<span style="color:{card_tc};font-size:15px;font-weight:700;margin-left:8px;">'
                                    f'{match_pct}% match with majority ({n_match}/{n_q} questions)</span></div>'
                                )
                                st.markdown(match_card, unsafe_allow_html=True)
                            else:
                                fig_solo = go.Figure(go.Bar(
                                    y=[q[:38]+"…" if len(q)>38 else q for q in real_my["question"].tolist()],
                                    x=[1]*n_q, orientation="h",
                                    marker_color=COLORS[:n_q],
                                    hovertemplate="<b>%{y}</b><br>Answer: %{customdata}<extra></extra>",
                                    customdata=real_my["answer"].tolist(),
                                    text=real_my["answer"].tolist(),
                                    textposition="inside",
                                    textfont=dict(color="white", size=10)
                                ))
                                fig_solo.update_layout(
                                    title="Questions & Answers Overview",
                                    height=300,
                                    xaxis=dict(showticklabels=False, showgrid=False),
                                    margin=dict(t=40,b=10,l=10,r=10),
                                    paper_bgcolor="white", plot_bgcolor="white", showlegend=False
                                )
                                st.plotly_chart(fig_solo, use_container_width=True, key="mcq_ind_solo")

                        # ── Per-question breakdown ──
                        if has_others:
                            s = "s" if n_others > 1 else ""
                            badge_others = f'<span style="background:#10b981;color:white;padding:2px 10px;border-radius:20px;font-size:11px;font-weight:600;margin-left:10px;">vs {n_others} other respondent{s}</span>'
                        else:
                            badge_others = '<span style="background:#f59e0b;color:white;padding:2px 10px;border-radius:20px;font-size:11px;font-weight:600;margin-left:10px;">Only respondent so far</span>'
                        section_header = (
                            '<div style="background:linear-gradient(135deg,#ede9fe,#dbeafe);border-radius:12px;'
                            'padding:14px 20px;margin:18px 0 12px;border-left:4px solid #6366f1;">'
                            '<span style="color:#4f46e5;font-size:15px;font-weight:700;">📋 Question-by-Question Breakdown</span>'
                            + badge_others + '</div>'
                        )
                        st.markdown(section_header, unsafe_allow_html=True)

                        for qi, (_, row) in enumerate(real_my.iterrows()):
                            q_text = row["question"]
                            my_ans = row["answer"]
                            short_q = q_text[:90]+"…" if len(q_text)>90 else q_text
                            grp = real_other[real_other["question"]==q_text]["answer"].value_counts() if has_others else pd.Series(dtype=int)
                            grp_total = grp.sum() if not grp.empty else 0
                            grp_top = grp.index[0] if not grp.empty else None

                            # Build badge HTML using double-quotes only to avoid f-string conflicts
                            if grp_top == my_ans:
                                match_badge = '<span style="background:#dcfce7;color:#16a34a;padding:2px 8px;border-radius:20px;font-size:11px;font-weight:600;">✅ Most popular</span>'
                            elif grp_total > 0:
                                match_badge = '<span style="background:#fef3c7;color:#d97706;padding:2px 8px;border-radius:20px;font-size:11px;font-weight:600;">⚡ Different from majority</span>'
                            else:
                                match_badge = ""

                            q_num_span = f'<span style="background:#6366f1;color:white;border-radius:20px;padding:2px 10px;font-size:11px;font-weight:700;">Q{qi+1}</span>'
                            ans_span = f'<span style="color:#4f46e5;font-size:13px;font-weight:700;">&#10004; Your answer: {my_ans}</span>'

                            q_html = (
                                '<div style="background:white;border-left:4px solid #6366f1;border-radius:12px;'
                                'padding:12px 18px;margin:8px 0 4px;box-shadow:0 2px 10px rgba(99,102,241,0.07);">'
                                '<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px;">'
                                + q_num_span + match_badge +
                                '</div>'
                                f'<p style="color:#1e1b4b;font-weight:600;font-size:14px;margin:0 0 10px;line-height:1.5;">{short_q}</p>'
                                '<div style="background:linear-gradient(135deg,#ede9fe,#dbeafe);border-radius:8px;padding:8px 14px;display:inline-block;">'
                                + ans_span +
                                '</div></div>'
                            )
                            st.markdown(q_html, unsafe_allow_html=True)

                            if has_others and not grp.empty:
                                all_q_ans = grp.index.tolist() + ([my_ans] if my_ans not in grp.index else [])
                                all_q_cnt = [grp.get(a, 0) + (1 if a==my_ans else 0) for a in all_q_ans]
                                total_votes = sum(all_q_cnt)
                                all_pct = [round(c/total_votes*100,1) for c in all_q_cnt]

                                qa, qb = st.columns(2)
                                with qa:
                                    fig_qp = go.Figure(go.Pie(
                                        labels=all_q_ans, values=all_q_cnt, hole=0.42,
                                        marker_colors=["#6366f1" if o==my_ans else COLORS[ci%len(COLORS)] for ci,o in enumerate(all_q_ans)],
                                        hovertemplate="<b>%{label}</b><br>Votes: %{value}<br>%{percent}<extra></extra>",
                                        textinfo="percent+label",
                                        pull=[0.1 if o==my_ans else 0 for o in all_q_ans]
                                    ))
                                    fig_qp.update_layout(height=230, margin=dict(t=24,b=8,l=8,r=8),
                                        paper_bgcolor="white", showlegend=False,
                                        title=dict(text="All votes (yours pulled out)", font=dict(size=11,color="#6b7280"), x=0.5))
                                    st.plotly_chart(fig_qp, use_container_width=True, key=f"mcq_qp_{qi}")
                                with qb:
                                    fig_qh = go.Figure(go.Bar(
                                        y=all_q_ans, x=all_q_cnt, orientation="h",
                                        marker_color=["#6366f1" if o==my_ans else "#c7d2fe" for o in all_q_ans],
                                        hovertemplate="<b>%{y}</b>: %{x} votes (%{customdata}%)<extra></extra>",
                                        customdata=all_pct,
                                        text=[f"{p}%" for p in all_pct], textposition="outside"
                                    ))
                                    fig_qh.update_layout(height=230, margin=dict(t=24,b=8,l=8,r=50),
                                        paper_bgcolor="white", plot_bgcolor="#fafafa",
                                        xaxis_title="Votes",
                                        title=dict(text="Purple = your choice", font=dict(size=11,color="#6b7280"), x=0))
                                    st.plotly_chart(fig_qh, use_container_width=True, key=f"mcq_qb_{qi}")

                        # ── Download ──
                        st.markdown("<br>", unsafe_allow_html=True)
                        dl_rows = [{"Q#": f"Q{i+1}", "Question": r["question"], "Answer": r["answer"],
                                    "Respondent": sel_name, "Email": sel_email, "Date": sel_date,
                                    "Topic": topic, "Type": survey_type}
                                   for i, (_, r) in enumerate(real_my.iterrows())]
                        if dl_rows:
                            dl_df = pd.DataFrame(dl_rows)
                            dc1, dc2 = st.columns(2)
                            with dc1:
                                st.download_button(
                                    label=f"⬇️ Download {sel_name}'s Report (CSV)",
                                    data=dl_df.to_csv(index=False),
                                    file_name=f"{sel_name.replace(' ','_')}_{topic.replace(' ','_')}.csv",
                                    mime="text/csv", use_container_width=True
                                )
                            with dc2:
                                txt_dl = f"SURVEY REPORT\n{'='*50}\nRespondent: {sel_name} ({sel_email})\nSurvey: {topic} ({survey_type})\nDate: {sel_date}\n{'='*50}\n\n"
                                for dr in dl_rows:
                                    txt_dl += f"{dr['Q#']}. {dr['Question']}\n   Answer: {dr['Answer']}\n\n"
                                st.download_button(
                                    label=f"⬇️ Download {sel_name}'s Report (TXT)",
                                    data=txt_dl,
                                    file_name=f"{sel_name.replace(' ','_')}_{topic.replace(' ','_')}.txt",
                                    mime="text/plain", use_container_width=True
                                )


                    # ── Open-ended individual ──
                    else:
                        st.markdown(f"""
                        <div style="background:linear-gradient(135deg,#ede9fe,#dbeafe);border-radius:12px;
                            padding:14px 20px;margin-bottom:16px;border-left:4px solid #6366f1;">
                            <span style="color:#4f46e5;font-size:15px;font-weight:700;">📝 {sel_name}'s Open-ended Responses</span>
                        </div>""", unsafe_allow_html=True)
                        for qi, (_, row) in enumerate(my_answers.iterrows()):
                            st.markdown(f"""
                            <div style="background:white;border-left:4px solid #6366f1;border-radius:12px;
                                padding:14px 18px;margin:8px 0;box-shadow:0 2px 8px rgba(99,102,241,0.08);">
                                <span style="background:#6366f1;color:white;border-radius:20px;padding:2px 10px;
                                    font-size:11px;font-weight:700;">Q{qi+1}</span>
                                <p style="color:#1e1b4b;font-weight:600;margin:8px 0 6px;font-size:14px;">{row["question"]}</p>
                                <p style="color:#374151;font-size:13px;line-height:1.6;margin:0;background:#f5f3ff;
                                    padding:10px 14px;border-radius:8px;">{row["answer"]}</p>
                            </div>""", unsafe_allow_html=True)

                        # Download for open-ended
                        st.markdown("<br>", unsafe_allow_html=True)
                        oe_rows = [{"Q#": f"Q{i+1}", "Question": r["question"], "Answer": r["answer"],
                                    "Respondent": sel_name, "Email": sel_email, "Date": sel_date}
                                   for i, (_, r) in enumerate(my_answers.iterrows())]
                        if oe_rows:
                            oe_df = pd.DataFrame(oe_rows)
                            oe1, oe2 = st.columns(2)
                            with oe1:
                                st.download_button(
                                    label=f"⬇️ Download {sel_name}'s Report (CSV)",
                                    data=oe_df.to_csv(index=False),
                                    file_name=f"{sel_name.replace(' ','_')}_{topic.replace(' ','_')}.csv",
                                    mime="text/csv", use_container_width=True
                                )
                            with oe2:
                                oe_txt = f"SURVEY REPORT\n{'='*50}\nRespondent: {sel_name} ({sel_email})\nSurvey: {topic} (Open-ended)\nDate: {sel_date}\n{'='*50}\n\n"
                                for oe in oe_rows:
                                    oe_txt += f"{oe['Q#']}. {oe['Question']}\n   Answer: {oe['Answer']}\n\n"
                                st.download_button(
                                    label=f"⬇️ Download {sel_name}'s Report (TXT)",
                                    data=oe_txt,
                                    file_name=f"{sel_name.replace(' ','_')}_{topic.replace(' ','_')}.txt",
                                    mime="text/plain", use_container_width=True
                                )

            # ════════════════════════════════════
            # GROUP SUMMARY VIEW
            # ════════════════════════════════════
            else:
                total = len(submissions)
                unique_r = submissions["respondent_name"].nunique()
                last_date = submissions.iloc[-1]["submission_date"][:10]
                n_q = all_answers["question"].nunique()

                k1,k2,k3,k4 = st.columns(4)
                with k1: st.markdown(kpi("linear-gradient(135deg,#667eea,#764ba2)","📋","Total Responses",total), unsafe_allow_html=True)
                with k2: st.markdown(kpi("linear-gradient(135deg,#f093fb,#f5576c)","👥","Respondents",unique_r), unsafe_allow_html=True)
                with k3: st.markdown(kpi("linear-gradient(135deg,#4facfe,#00f2fe)","❓","Questions",n_q), unsafe_allow_html=True)
                with k4: st.markdown(kpi("linear-gradient(135deg,#43e97b,#38f9d7)","📅","Last Response",last_date), unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

                if survey_type == "Likert":
                    avg_score = round(all_answers["score"].mean(), 2)

                    c1, c2 = st.columns(2)
                    with c1:
                        cnts = all_answers["answer"].value_counts()
                        fig_d = go.Figure(go.Pie(
                            labels=cnts.index.tolist(), values=cnts.values.tolist(), hole=0.55,
                            marker_colors=["#ef4444","#fb923c","#fbbf24","#10b981","#6366f1"],
                            hovertemplate="<b>%{label}</b><br>Count: %{value}<br>%{percent}<extra></extra>",
                            textinfo="percent"
                        ))
                        fig_d.add_annotation(text=f"<b>{avg_score}</b><br>avg", x=0.5, y=0.5,
                            font=dict(size=18,color="#4f46e5"), showarrow=False)
                        fig_d.update_layout(title="Overall Response Distribution", height=320,
                            margin=dict(t=40,b=10,l=10,r=10), paper_bgcolor="white",
                            legend=dict(orientation="h", y=-0.15))
                        st.plotly_chart(fig_d, use_container_width=True, key="grp_donut")

                    with c2:
                        q_avgs = all_answers.groupby("question")["score"].mean().round(2).reset_index()
                        q_avgs["short"] = q_avgs["question"].apply(lambda x: x[:42]+"…" if len(x)>42 else x)
                        q_avgs = q_avgs.sort_values("score")
                        fig_b = go.Figure(go.Bar(
                            x=q_avgs["score"], y=q_avgs["short"], orientation="h",
                            marker=dict(color=q_avgs["score"], colorscale="Viridis", showscale=False),
                            hovertemplate="<b>%{y}</b><br>Avg: %{x:.2f}/5<extra></extra>",
                            text=q_avgs["score"], textposition="outside"
                        ))
                        fig_b.update_layout(title="Average Score per Question", height=320,
                            xaxis=dict(range=[0,5.5]), margin=dict(t=40,b=10,l=10,r=60),
                            paper_bgcolor="white", plot_bgcolor="#fafafa")
                        st.plotly_chart(fig_b, use_container_width=True, key="grp_bar")

                    # Per-respondent avg score bar
                    if unique_r > 1:
                        resp_avgs = all_answers.groupby("respondent_name")["score"].mean().round(2).reset_index()
                        fig_ra = go.Figure(go.Bar(
                            x=resp_avgs["respondent_name"], y=resp_avgs["score"],
                            marker_color=COLORS[:len(resp_avgs)],
                            hovertemplate="<b>%{x}</b><br>Avg Score: %{y:.2f}/5<extra></extra>",
                            text=resp_avgs["score"], textposition="outside"
                        ))
                        fig_ra.update_layout(title="Average Score by Respondent", height=300,
                            yaxis=dict(range=[0,5.5]), margin=dict(t=40,b=40,l=20,r=20),
                            paper_bgcolor="white", plot_bgcolor="#fafafa")
                        st.plotly_chart(fig_ra, use_container_width=True, key="grp_resp_avg")

                    # Stacked response bar
                    order = ["Strongly Disagree","Disagree","Neutral","Agree","Strongly Agree"]
                    clr_map = {"Strongly Disagree":"#ef4444","Disagree":"#fb923c","Neutral":"#fbbf24",
                               "Agree":"#10b981","Strongly Agree":"#6366f1"}
                    pivot = all_answers.groupby(["question","answer"]).size().reset_index(name="count")
                    qs_s = {q:(q[:48]+"…" if len(q)>48 else q) for q in pivot["question"].unique()}
                    fig_st = go.Figure()
                    for ans in order:
                        d = pivot[pivot["answer"]==ans]
                        if not d.empty:
                            fig_st.add_trace(go.Bar(
                                name=ans, x=[qs_s.get(q,q) for q in d["question"]], y=d["count"],
                                marker_color=clr_map[ans],
                                hovertemplate=f"<b>{ans}</b><br>Q: %{{x}}<br>Count: %{{y}}<extra></extra>"
                            ))
                    fig_st.update_layout(barmode="stack", title="Response Breakdown per Question",
                        height=360, xaxis_tickangle=-20, legend=dict(orientation="h",y=1.1),
                        margin=dict(t=60,b=80,l=20,r=20), paper_bgcolor="white", plot_bgcolor="#fafafa")
                    st.plotly_chart(fig_st, use_container_width=True, key="grp_stack")

                elif survey_type == "MCQ":
                    real_all = all_answers[~all_answers["question"].str[:2].isin(["A)","B)","C)","D)"]) & (all_answers["question"].str.len()>8)]
                    questions_list = [q for q in real_all["question"].unique()]

                    for qi, question in enumerate(questions_list):
                        q_data = real_all[real_all["question"]==question]
                        q_counts = q_data["answer"].value_counts().reset_index()
                        q_counts.columns = ["option","count"]
                        q_counts["pct"] = (q_counts["count"]/q_counts["count"].sum()*100).round(1)
                        short_q = question[:80]+"…" if len(question)>80 else question

                        st.markdown(f"""
                        <div style="background:white;border-left:4px solid #6366f1;border-radius:10px;
                            padding:12px 18px;margin:16px 0 4px;box-shadow:0 2px 8px rgba(99,102,241,0.08);">
                            <span style="color:#6366f1;font-size:11px;font-weight:700;">Q{qi+1}</span>
                            <span style="color:#1e1b4b;font-size:14px;font-weight:600;margin-left:8px;">{short_q}</span>
                        </div>""", unsafe_allow_html=True)

                        ca, cb = st.columns(2)
                        with ca:
                            fig_p = go.Figure(go.Pie(
                                labels=q_counts["option"].tolist(), values=q_counts["count"].tolist(),
                                hole=0.45, marker_colors=COLORS[:len(q_counts)],
                                hovertemplate="<b>%{label}</b><br>Votes: %{value}<br>%{percent}<extra></extra>",
                                textinfo="percent+label"
                            ))
                            fig_p.update_layout(height=250, margin=dict(t=8,b=8,l=8,r=8),
                                paper_bgcolor="white", showlegend=False)
                            st.plotly_chart(fig_p, use_container_width=True, key=f"grp_pie_{qi}")
                        with cb:
                            fig_h = go.Figure(go.Bar(
                                y=q_counts["option"].tolist(), x=q_counts["count"].tolist(),
                                orientation="h", marker_color=COLORS[:len(q_counts)],
                                hovertemplate="<b>%{y}</b><br>Votes: %{x} (%{customdata}%)<extra></extra>",
                                customdata=q_counts["pct"].tolist(),
                                text=[f"{p}%" for p in q_counts["pct"]], textposition="outside"
                            ))
                            fig_h.update_layout(height=250, margin=dict(t=8,b=8,l=8,r=50),
                                paper_bgcolor="white", plot_bgcolor="#fafafa",
                                xaxis_title="Votes", yaxis_title="")
                            st.plotly_chart(fig_h, use_container_width=True, key=f"grp_hbar_{qi}")

                else:  # Open-ended group
                    questions_list = all_answers["question"].unique()
                    for qi, question in enumerate(questions_list):
                        q_data = all_answers[all_answers["question"]==question]
                        st.markdown(f"""
                        <div style="background:white;border-left:4px solid #6366f1;border-radius:10px;
                            padding:12px 18px;margin:14px 0 4px;">
                            <span style="color:#6366f1;font-size:11px;font-weight:700;">Q{qi+1}</span>
                            <span style="color:#1e1b4b;font-size:14px;font-weight:600;margin-left:8px;">{question}</span>
                        </div>""", unsafe_allow_html=True)
                        for i, r in enumerate(q_data["respondent_name"].values):
                            ans = q_data.iloc[i]["answer"]
                            st.markdown(f"""<div style="background:#f5f3ff;border-radius:8px;padding:10px 14px;
                                margin:4px 0;border-left:3px solid #6366f1;">
                                <b style="color:#6366f1;font-size:12px;">{r}</b>
                                <span style="color:#374151;font-size:13px;margin-left:8px;">{ans}</span>
                            </div>""", unsafe_allow_html=True)

                # ── AI Insights button ──
                st.markdown("<br>", unsafe_allow_html=True)
                if st.button("🤖 Generate AI Group Insights", key="grp_ai"):
                    if survey_type == "Likert":
                        q_summary = all_answers.groupby("question")["score"].mean().round(2)
                        summary_txt = "\n".join([f"- {q[:55]}: {s}/5" for q,s in q_summary.items()])
                    elif survey_type == "MCQ":
                        real_all2 = all_answers[~all_answers["question"].str[:2].isin(["A)","B)","C)","D)"]) & (all_answers["question"].str.len()>8)]
                        summary_txt = "\n".join([f"- {q[:55]}: most chose '{real_all2[real_all2['question']==q]['answer'].value_counts().index[0]}'" for q in real_all2["question"].unique()])
                    else:
                        summary_txt = f"{total} open-ended responses collected"
                    with st.spinner("Generating..."):
                        insight = generate_llm(
                            f"""Survey "{topic}" ({survey_type}), {total} respondents.\n{summary_txt}\nWrite exactly 3 bullet insights (max 15 words each). Start each with •.""",
                            model="llama-3.3-70b-versatile"
                        )
                    bullets = [b.strip() for b in insight.split("\n") if b.strip()][:4]
                    rows_html = "".join([f"<div style='display:flex;gap:10px;padding:8px 0;border-bottom:1px solid #f0f0f0;'><span style='color:#6366f1;'>⭐</span><span style='color:#374151;font-size:13px;'>{b.lstrip('•-* ')}</span></div>" for b in bullets])
                    st.markdown(f"<div style='background:white;border-radius:12px;padding:16px 20px;border:1px solid #e0e7ff;'>{rows_html}</div>", unsafe_allow_html=True)

                # ── Export ──
                with st.expander("📥 Export Data"):
                    rows_csv = []
                    for _, sub in submissions.iterrows():
                        ans = pd.read_sql_query("SELECT question,answer,score FROM survey_answers WHERE submission_id=?",
                            conn, params=(sub["id"],))
                        for _, a in ans.iterrows():
                            rows_csv.append({"Name":sub["respondent_name"],"Email":sub["respondent_email"],
                                "Topic":topic,"Type":survey_type,"Date":sub["submission_date"],
                                "Question":a["question"],"Answer":a["answer"],"Score":a["score"] or "-"})
                    if rows_csv:
                        st.download_button("⬇️ Download CSV",
                            pd.DataFrame(rows_csv).to_csv(index=False),
                            f"survey_{topic.replace(' ','_')}_{survey_type}.csv","text/csv")

# =========================
# PAGE 4 – ALL RESPONSES
# =========================

elif menu == "Responses":

    st.markdown("""
    <div style="background:linear-gradient(135deg,#f59e0b,#ef4444);border-radius:18px;
        padding:24px 32px;margin-bottom:24px;box-shadow:0 8px 32px rgba(245,158,11,0.25);">
        <div style="display:flex;align-items:center;gap:14px;">
            <div style="font-size:36px;">🗂️</div>
            <div>
                <div style="color:white;font-size:26px;font-weight:800;">All Survey Responses</div>
                <div style="color:rgba(255,255,255,0.8);font-size:13px;margin-top:2px;">
                    Every submission · Full answers · Download anytime
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    all_subs = pd.read_sql_query(
        "SELECT * FROM survey_submissions ORDER BY id DESC", conn
    )

    if all_subs.empty:
        st.info("No responses yet. Take a survey first!")
    else:
        # ── KPI row ──
        total_r = len(all_subs)
        unique_p = all_subs["respondent_name"].nunique()
        unique_s = all_subs.groupby(["survey_topic","survey_type"]).ngroups
        latest   = all_subs.iloc[0]["submission_date"][:10] if all_subs.iloc[0]["submission_date"] else "-"

        k1,k2,k3,k4 = st.columns(4)
        def kpi2(bg, icon, label, val):
            return (f'<div style="background:{bg};border-radius:14px;padding:18px 12px;text-align:center;'
                    f'box-shadow:0 6px 20px rgba(0,0,0,0.10);">'
                    f'<div style="font-size:22px;">{icon}</div>'
                    f'<div style="color:rgba(255,255,255,0.8);font-size:10px;font-weight:700;text-transform:uppercase;'
                    f'letter-spacing:1px;margin:5px 0 3px;">{label}</div>'
                    f'<div style="color:white;font-size:28px;font-weight:800;line-height:1;">{val}</div>'
                    f'</div>')
        with k1: st.markdown(kpi2("linear-gradient(135deg,#f59e0b,#d97706)","📋","Total Responses",total_r), unsafe_allow_html=True)
        with k2: st.markdown(kpi2("linear-gradient(135deg,#6366f1,#4f46e5)","👥","Unique Respondents",unique_p), unsafe_allow_html=True)
        with k3: st.markdown(kpi2("linear-gradient(135deg,#10b981,#059669)","📊","Surveys Taken",unique_s), unsafe_allow_html=True)
        with k4: st.markdown(kpi2("linear-gradient(135deg,#06b6d4,#0891b2)","📅","Latest Response",latest), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Filters ──
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            all_topics = ["All Topics"] + sorted(all_subs["survey_topic"].unique().tolist())
            filter_topic = st.selectbox("Filter by Topic", all_topics, key="resp_topic_filter")
        with fc2:
            all_types = ["All Types", "MCQ", "Likert", "Open-ended"]
            filter_type = st.selectbox("Filter by Type", all_types, key="resp_type_filter")
        with fc3:
            all_names = ["All Respondents"] + sorted(all_subs["respondent_name"].unique().tolist())
            filter_name = st.selectbox("Filter by Respondent", all_names, key="resp_name_filter")

        filtered = all_subs.copy()
        if filter_topic != "All Topics":
            filtered = filtered[filtered["survey_topic"] == filter_topic]
        if filter_type != "All Types":
            filtered = filtered[filtered["survey_type"] == filter_type]
        if filter_name != "All Respondents":
            filtered = filtered[filtered["respondent_name"] == filter_name]

        st.markdown(f'''<div style="color:#6b7280;font-size:13px;margin-bottom:12px;">
            Showing <b>{len(filtered)}</b> of <b>{total_r}</b> responses</div>''', unsafe_allow_html=True)

        # ── Response cards ──
        for _, sub in filtered.iterrows():
            sub_id   = sub["id"]
            name     = sub["respondent_name"]
            email    = sub["respondent_email"]
            topic    = sub["survey_topic"]
            stype    = sub["survey_type"]
            date     = str(sub["submission_date"])[:10] if sub["submission_date"] else "-"

            answers = pd.read_sql_query(
                "SELECT question, answer, score FROM survey_answers WHERE submission_id=? ORDER BY id",
                conn, params=(sub_id,)
            )
            n_ans = len(answers[~answers["question"].str[:2].isin(["A)","B)","C)","D)"])])

            with st.expander(f"🆔 Response #{sub_id}  ·  {name}  ·  {topic} ({stype})  ·  {date}", expanded=False):
                # Header card
                header_html = (
                    f'<div style="background:linear-gradient(135deg,#6366f1,#a855f7);border-radius:12px;'
                    f'padding:16px 20px;margin-bottom:14px;display:flex;justify-content:space-between;'
                    f'align-items:center;flex-wrap:wrap;gap:10px;">'
                    f'<div>'
                    f'<div style="color:white;font-size:17px;font-weight:800;">{name}</div>'
                    f'<div style="color:rgba(255,255,255,0.75);font-size:12px;">{email}</div>'
                    f'</div>'
                    f'<div style="display:flex;gap:8px;flex-wrap:wrap;">'
                    f'<span style="background:rgba(255,255,255,0.2);color:white;padding:4px 14px;border-radius:20px;font-size:12px;font-weight:600;">📋 {topic}</span>'
                    f'<span style="background:rgba(255,255,255,0.2);color:white;padding:4px 14px;border-radius:20px;font-size:12px;font-weight:600;">{stype}</span>'
                    f'<span style="background:rgba(255,255,255,0.2);color:white;padding:4px 14px;border-radius:20px;font-size:12px;font-weight:600;">📅 {date}</span>'
                    f'<span style="background:#fbbf24;color:#92400e;padding:4px 14px;border-radius:20px;font-size:12px;font-weight:700;">🆔 #{sub_id}</span>'
                    f'<span style="background:rgba(255,255,255,0.2);color:white;padding:4px 14px;border-radius:20px;font-size:12px;">{n_ans} answers</span>'
                    f'</div></div>'
                )
                st.markdown(header_html, unsafe_allow_html=True)

                # Answers
                real_ans = answers[~answers["question"].str[:2].isin(["A)","B)","C)","D)"])]
                for qi, (_, row) in enumerate(real_ans.iterrows()):
                    score_badge = ""
                    if row["score"] and str(row["score"]) != "None":
                        s = int(row["score"])
                        score_colors = {5:"#10b981",4:"#34d399",3:"#fbbf24",2:"#f87171",1:"#ef4444"}
                        sc = score_colors.get(s,"#6b7280")
                        score_badge = f'<span style="background:{sc};color:white;padding:2px 8px;border-radius:12px;font-size:11px;font-weight:700;margin-left:8px;">{s}/5</span>'

                    qa_html = (
                        f'<div style="background:white;border-left:4px solid #6366f1;border-radius:10px;'
                        f'padding:12px 16px;margin:6px 0;box-shadow:0 2px 8px rgba(99,102,241,0.07);">'
                        f'<div style="display:flex;align-items:center;gap:6px;margin-bottom:6px;">'
                        f'<span style="background:#6366f1;color:white;border-radius:20px;padding:2px 9px;font-size:11px;font-weight:700;">Q{qi+1}</span>'
                        + score_badge +
                        f'</div>'
                        f'<p style="color:#374151;font-size:13px;font-weight:600;margin:0 0 6px;">{row["question"]}</p>'
                        f'<div style="background:#f5f3ff;border-radius:6px;padding:7px 12px;">'
                        f'<span style="color:#4f46e5;font-size:13px;font-weight:700;">→ {row["answer"]}</span>'
                        f'</div></div>'
                    )
                    st.markdown(qa_html, unsafe_allow_html=True)

                # Download this response
                st.markdown("<br>", unsafe_allow_html=True)
                dl1, dl2 = st.columns(2)
                dl_data = [{"Q#":f"Q{i+1}","Question":r["question"],"Answer":r["answer"],
                            "Score":r["score"] or "-","Respondent":name,"Email":email,
                            "Topic":topic,"Type":stype,"Date":date,"Response#":sub_id}
                           for i,(_, r) in enumerate(real_ans.iterrows())]
                if dl_data:
                    with dl1:
                        st.download_button(
                            f"⬇️ Download #{sub_id} CSV",
                            pd.DataFrame(dl_data).to_csv(index=False),
                            f"response_{sub_id}_{name.replace(chr(32),chr(95))}.csv",
                            "text/csv", use_container_width=True, key=f"dl_csv_{sub_id}"
                        )
                    with dl2:
                        txt = f"RESPONSE #{sub_id}\n{'='*40}\nRespondent: {name} ({email})\nSurvey: {topic} ({stype})\nDate: {date}\n{'='*40}\n\n"
                        for d in dl_data:
                            txt += f"{d['Q#']}. {d['Question']}\n   Answer: {d['Answer']}"
                            if d['Score'] != '-': txt += f" (Score: {d['Score']}/5)"
                            txt += "\n\n"
                        st.download_button(
                            f"⬇️ Download #{sub_id} TXT",
                            txt,
                            f"response_{sub_id}_{name.replace(chr(32),chr(95))}.txt",
                            "text/plain", use_container_width=True, key=f"dl_txt_{sub_id}"
                        )

        # ── Download ALL ──
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('''<div style="background:linear-gradient(135deg,#ede9fe,#dbeafe);border-radius:12px;
            padding:14px 20px;border-left:4px solid #6366f1;margin-bottom:10px;">
            <span style="color:#4f46e5;font-size:14px;font-weight:700;">📥 Download All Responses</span>
            <span style="color:#6b7280;font-size:13px;margin-left:8px;">Export complete dataset</span>
        </div>''', unsafe_allow_html=True)

        all_answers = pd.read_sql_query(
            """SELECT ss.id as response_id, ss.respondent_name, ss.respondent_email,
                      ss.survey_topic, ss.survey_type, ss.submission_date,
                      sa.question, sa.answer, sa.score
               FROM survey_submissions ss
               JOIN survey_answers sa ON sa.submission_id = ss.id
               ORDER BY ss.id DESC""", conn
        )
        if not all_answers.empty:
            ea1, ea2 = st.columns(2)
            with ea1:
                st.download_button(
                    "⬇️ Download All Responses (CSV)",
                    all_answers.to_csv(index=False),
                    "all_responses.csv", "text/csv",
                    use_container_width=True, key="dl_all_csv"
                )
            with ea2:
                sub_only = all_subs[["id","respondent_name","respondent_email","survey_topic","survey_type","submission_date"]]
                sub_only.columns = ["Response#","Name","Email","Topic","Type","Date"]
                st.download_button(
                    "⬇️ Download Submissions List (CSV)",
                    sub_only.to_csv(index=False),
                    "all_submissions.csv", "text/csv",
                    use_container_width=True, key="dl_subs_csv"
                )


#streamlit run app.py
#.venv\Scripts\activate
#python -m streamlit run app.py
import streamlit as st
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

st.set_page_config(page_title="AI Study Assistant", page_icon="🤖", layout="centered")

st.markdown("""
<style>
    /* ── Base & font ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* ── Buttons ── */
    .stButton > button {
        background-color: #667eea;
        color: white;
        font-size: 16px;
        padding: 10px 20px;
        border-radius: 8px;
        border: none;
        width: 100%;
    }
    .stButton > button:hover {
        background-color: #5567d4;
        color: white;
    }

    /* ── Output cards ── */
    .question-box {
        background-color: #1e1e2e;
        color: #e2e8f0 !important;
        padding: 15px;
        margin: 10px 0;
        border-radius: 10px;
        border-left: 4px solid #667eea;
    }
    .question-box b {
        color: #ffffff !important;
    }
    .summary-box {
        background-color: #1a2e22;
        color: #d1fae5 !important;
        padding: 18px;
        margin: 10px 0;
        border-radius: 10px;
        border-left: 4px solid #38a169;
        font-size: 15px;
        line-height: 1.7;
    }
    .summary-box li {
        color: #d1fae5 !important;
    }

    /* ── Section divider ── */
    .section-divider {
        border: none;
        border-top: 2px solid #e2e8f0;
        margin: 28px 0;
    }

    /* ── Mode tabs styling tweak ── */
    div[data-testid="stTabs"] button {
        font-size: 15px;
        font-weight: 600;
    }

    /* ── Footer banner ── */
    .creator {
        text-align: center;
        padding: 20px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-top: 30px;
    }

    /* ── Stats caption ── */
    .stats-bar {
        font-size: 13px;
        color: #718096;
        margin-bottom: 6px;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ──────────────────────────────────────────────────────────────────
st.title("🤖 AI Study Assistant")
st.caption("Powered by Google Flan-T5 · Generate questions & summarise your notes")

# ── Model loading (cached so it only downloads once) ─────────────────────────
@st.cache_resource
def load_model():
    model_name = "google/flan-t5-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model

with st.spinner("Loading AI model (first run may take a minute)…"):
    tokenizer, model = load_model()

# ── Core inference helper ────────────────────────────────────────────────────
def ask_ai(prompt: str, max_input_length: int = 450, max_output_length: int = 400) -> str:
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=max_input_length,
        truncation=True,
    )
    outputs = model.generate(
        **inputs,
        max_length=max_output_length,
        num_beams=6,
        no_repeat_ngram_size=3,
        early_stopping=True,
        temperature=0.5,
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# ── Shared text input ────────────────────────────────────────────────────────
st.markdown("### 📝 Enter Your Text")
text = st.text_area(
    "Paste your notes or paragraph here (recommended: under 800 characters)",
    height=170,
    placeholder="e.g. Photosynthesis is the process by which green plants use sunlight, water and CO₂ to produce food and release oxygen…",
)

# Live stats
if text:
    words = text.split()
    unique_words = len(set(words))
    avg_len = np.mean([len(w) for w in words])
    char_count = len(text)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Words", len(words))
    col2.metric("Unique", unique_words)
    col3.metric("Avg word len", f"{avg_len:.1f}")
    col4.metric("Characters", char_count)

st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

# ── Feature tabs ─────────────────────────────────────────────────────────────
tab_q, tab_s = st.tabs(["❓  Generate Questions", "📄  Summarize Text"])

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 1 — Question Generation
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_q:
    num_q = st.slider("Number of questions to generate", min_value=3, max_value=7, value=5)

    if st.button("⚡ Generate Questions", key="btn_questions"):
        if not text.strip():
            st.warning("Please enter some text above first.")
        else:
            working_text = text[:800] if len(text) > 800 else text
            if len(text) > 800:
                st.warning("Text trimmed to first 800 characters for best results.")

            with st.spinner("Thinking…"):
                q_labels = " ".join([f"Q{i+1}: [question {i+1}]" for i in range(num_q)])
                prompt = (
                    f"Text: {working_text}\n\n"
                    f"Generate {num_q} questions about this text. "
                    f"Write them numbered like:\n{q_labels}"
                )
                result = ask_ai(prompt, max_input_length=450, max_output_length=400)

            # Parse output
            lines = result.split('\n')
            questions = []
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                if line[0] in "Q123456789" or line.startswith(('1.', '2.', '3.', '4.', '5.', '6.', '7.')):
                    questions.append(line)
                elif len(questions) < num_q and len(line) > 10:
                    questions.append(f"{len(questions)+1}. {line}")

            if len(questions) >= 3:
                st.success(f"✅ Generated {min(len(questions), num_q)} questions")
                for q in questions[:num_q]:
                    st.markdown(f'<div class="question-box"><b>{q}</b></div>', unsafe_allow_html=True)
            else:
                # Fallback: keyword-based questions
                words_list = working_text.split()
                key_terms = [w for w in words_list if len(w) > 5][:5]
                st.info("ℹ️ Model returned minimal output — showing smart fallback questions.")
                fallback = [
                    "What is the main topic discussed in this text?",
                    f"What are the key points about {key_terms[0] if key_terms else 'the subject'}?",
                    f"How does the text explain {key_terms[1] if len(key_terms) > 1 else 'the main concept'}?",
                    "What are the important conclusions from this text?",
                    "Can you explain the main ideas in your own words?",
                    f"Why is {key_terms[2] if len(key_terms) > 2 else 'this topic'} significant?",
                    "What further questions does this topic raise?",
                ]
                for i, q in enumerate(fallback[:num_q], 1):
                    st.markdown(f'<div class="question-box"><b>Q{i}: {q}</b></div>', unsafe_allow_html=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 2 — Text Summarization
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_s:
    summary_style = st.radio(
        "Summary style",
        ["Concise (1–2 sentences)", "Detailed (key points)", "Bullet points"],
        horizontal=True,
    )

    if st.button("📄 Summarize Text", key="btn_summary"):
        if not text.strip():
            st.warning("Please enter some text above first.")
        else:
            working_text = text[:1000] if len(text) > 1000 else text
            if len(text) > 1000:
                st.warning("Text trimmed to first 1000 characters for best results.")

            with st.spinner("Summarizing…"):
                if summary_style == "Concise (1–2 sentences)":
                    prompt = (
                        f"Summarize the following text in one or two sentences:\n\n{working_text}"
                    )
                elif summary_style == "Detailed (key points)":
                    prompt = (
                        f"Write a detailed summary covering the key points of the following text:\n\n{working_text}"
                    )
                else:  # Bullet points
                    prompt = (
                        f"Summarize the following text as 3 to 5 bullet points. "
                        f"Start each point with a dash (-):\n\n{working_text}"
                    )

                summary = ask_ai(prompt, max_input_length=500, max_output_length=300)

            if summary.strip():
                st.success("✅ Summary ready")

                # Render bullet points as proper HTML list if requested
                if summary_style == "Bullet points":
                    items = [line.lstrip("-• ").strip() for line in summary.split('\n') if line.strip()]
                    bullets_html = "".join(f"<li style='margin-bottom:6px'>{item}</li>" for item in items)
                    st.markdown(
                        f'<div class="summary-box"><ul style="margin:0;padding-left:18px">{bullets_html}</ul></div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(f'<div class="summary-box">{summary}</div>', unsafe_allow_html=True)

                # Word reduction stats
                orig_words = len(text.split())
                summ_words = len(summary.split())
                reduction = max(0, round((1 - summ_words / orig_words) * 100))
                st.caption(f"📉 Reduced from **{orig_words}** words → **{summ_words}** words ({reduction}% shorter)")
            else:
                st.error("The model returned an empty summary. Try shorter or clearer text.")

# ── Footer ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="creator">
    <h3>🤖 AI Study Assistant</h3>
    <p>Question Generation &amp; Text Summarization</p>
    <p>Created by <strong>Rittik</strong> and <strong>Dibya</strong></p>
</div>
""", unsafe_allow_html=True)

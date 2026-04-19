import streamlit as st
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

st.set_page_config(page_title="AI Question Generator", page_icon="❓")

st.markdown("""
<style>
    .stButton > button {
        background-color: #667eea;
        color: white;
        font-size: 16px;
        padding: 10px;
    }
    .question-box {
        background-color: #f0f2f6;
        padding: 15px;
        margin: 10px 0;
        border-radius: 10px;
        border-left: 4px solid #667eea;
    }
    .creator {
        text-align: center;
        padding: 20px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-top: 30px;
    }
</style>
""", unsafe_allow_html=True)

st.title("❓ AI Question Generator from Notes")

@st.cache_resource
def load_model():
    model_name = "google/flan-t5-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model

tokenizer, model = load_model()

def ask_ai(prompt, max_input_length=450):
    inputs = tokenizer(prompt, return_tensors="pt", max_length=max_input_length, truncation=True)
    outputs = model.generate(
        **inputs,
        max_length=400,
        num_beams=6,
        no_repeat_ngram_size=3,
        early_stopping=True,
        temperature=0.5
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

text = st.text_area("Enter Text (for best results, keep under 800 characters)", height=150)

if text:
    words = text.split()
    df = pd.DataFrame({'word': words, 'length': [len(w) for w in words]})
    avg_length = np.mean([len(w) for w in words])
    st.caption(f"📊 Stats: {len(words)} words | {df['word'].nunique()} unique | Avg length: {avg_length:.1f}")

if st.button("Generate Questions"):
    if text:
        if len(text) > 800:
            st.warning("Text too long! Using first 800 characters")
            text = text[:800]
        
        st.info("Generating questions...")
        
        prompt = f"""Text: {text}

Generate 5 questions about this text. Write them as:

Q1: [first question]
Q2: [second question]
Q3: [third question]
Q4: [fourth question]
Q5: [fifth question]"""
        
        result = ask_ai(prompt, max_input_length=450)
        
        lines = result.split('\n')
        questions = []
        
        for line in lines:
            line = line.strip()
            if line and (line.startswith('Q') or line.startswith(('1.', '2.', '3.', '4.', '5.'))):
                questions.append(line)
            elif line and len(questions) < 5 and len(line) > 10:
                questions.append(f"{len(questions)+1}. {line}")
        
        if len(questions) >= 3:
            st.success(f"✅ Generated {len(questions)} questions:")
            for q in questions[:5]:
                st.markdown(f'<div class="question-box"><b>{q}</b></div>', unsafe_allow_html=True)
        else:
            words = text.split()
            key_terms = [w for w in words if len(w) > 5][:5]
            st.markdown("### Generated Questions:")
            st.write(f"1. What is the main topic discussed in this text?")
            st.write(f"2. What are the key points about {key_terms[0] if key_terms else 'the subject'}?")
            st.write(f"3. How does the text explain {key_terms[1] if len(key_terms) > 1 else 'the main concept'}?")
            st.write(f"4. What are the important conclusions from this text?")
            st.write(f"5. Can you explain the main ideas in your own words?")
    else:
        st.warning("Enter text")

st.markdown("""
<div class="creator">
    <h3>🤖 AI Question Generator</h3>
    <p>Created by <strong>Rittik</strong> and <strong>Dibya</strong></p>
</div>
""", unsafe_allow_html=True)
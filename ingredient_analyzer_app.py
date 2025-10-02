# Ingredient Analyzer — Streamlit app (single-file)
# -------------------------------------------------
# Purpose: Upload a product package image (food / skincare / medicine),
# OCR the ingredient list, analyze it with an LLM (Gemini), and present results in a clean UI.
#
# Requirements:
#   pip install streamlit pillow pytesseract opencv-python-headless numpy python-dotenv easyocr google-generativeai
# Notes:
#  - Install the Tesseract engine separately for pytesseract to work.
#  - Put your API key in a `.env` file as GEMINI_API_KEY (or GOOGLE_API_KEY)
#
# Run:
#   streamlit run ingredient_analyzer_app.py

import streamlit as st
from PIL import Image
import json
import re
import os
import pytesseract
from dotenv import load_dotenv

# -----------------------------
# Load API key from .env
# -----------------------------
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

# -----------------------------
# Tesseract setup
# -----------------------------
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Optional imports
try:
    import numpy as np
    import cv2
except Exception:
    cv2 = None
    np = None

# EasyOCR fallback
try:
    import easyocr
except Exception:
    easyocr = None

# Gemini import
try:
    import google.generativeai as genai
    genai.configure(api_key=GEMINI_API_KEY)
    GEMINI_AVAILABLE = True
except Exception:
    GEMINI_AVAILABLE = False
    genai = None

# -----------------------------
# Helper functions
# -----------------------------
def warn_missing_deps():
    if cv2 is None or pytesseract is None:
        st.warning(
            "OCR libraries not ready: install `opencv-python-headless`, `pytesseract` and the Tesseract engine."
        )
    if not GEMINI_AVAILABLE:
        st.info("`google-generativeai` not installed — Gemini analysis will be disabled.")
    if easyocr is None:
        st.info("Optional: install `easyocr` for better OCR fallback.")

def preprocess_for_ocr(pil_img: Image.Image):
    """Enhance image before OCR for better accuracy."""
    if cv2 is None or np is None:
        return pil_img

    img = np.array(pil_img.convert("RGB"))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Resize for better recognition
    gray = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_LINEAR)

    # Denoise
    gray = cv2.fastNlMeansDenoising(gray, h=30)

    # Adaptive threshold
    th = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY, 31, 15
    )

    # Sharpen edges
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharp = cv2.filter2D(th, -1, kernel)

    return Image.fromarray(sharp)

def clean_ocr_text(text: str) -> str:
    """Fix common OCR mistakes in ingredients."""
    fixes = {
        "0IL": "OIL",
        "O0": "OO",
        "1": "I",
        "l": "I",
    }
    for k, v in fixes.items():
        text = text.replace(k, v)
    return text

def extract_text_from_image(pil_img: Image.Image) -> str:
    """Extract ingredients text using Tesseract with preprocessing + EasyOCR fallback."""
    text = ""
    if pytesseract:
        pre = preprocess_for_ocr(pil_img)
        custom_config = r'--oem 3 --psm 6'
        text = pytesseract.image_to_string(pre, lang='eng', config=custom_config)

    # EasyOCR fallback if Tesseract result is weak
    if easyocr and (not text.strip() or len(text) < 20):
        reader = easyocr.Reader(['en'], gpu=False)
        result = reader.readtext(np.array(pil_img), detail=0, paragraph=True)
        text = "\n".join(result)

    text = clean_ocr_text(text)
    return re.sub(r"\n{2,}", "\n", text).strip()

def build_prompt(mode, product_type, ingredients, user_info):
    return f"""
You are an expert ingredient safety analyst.
Mode: {mode}
Product type: {product_type}
Ingredient list:
{ingredients}
User info: {json.dumps(user_info)}

Respond ONLY with a single valid JSON object with these keys:
  summary (string): one-line summary of harmfulness (<=20 words),
  harm_score (integer 0-100): 0 = safe, 100 = extremely harmful,
  details (string): multi-line explanation,
  side_effects (array): list of possible side effects,
  recommendations (array): list of recommended alternatives (name + why),
  followups (array): list of follow-up questions.
Keep JSON parseable. No extra commentary.
"""

def safe_json_parse(s: str):
    try:
        return json.loads(s)
    except Exception:
        m = re.search(r"\{.*\}", s, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    return None

# Sample product database
SAMPLE_PRODUCT_DB = [
    {"name": "GentleClean Skin Wash", "type": "skincare", "suitable_for": ["sensitive", "dry"], "why": "no sulfates, fragrance-free"},
    {"name": "PureFood Oil", "type": "food", "suitable_for": ["none"], "why": "no trans fats, natural oil"},
    {"name": "MildPain TAB", "type": "medicine", "suitable_for": ["none"], "why": "simple analgesic without codeine"},
]

def simple_recommendation_match(product_type, user_info):
    picks = [p for p in SAMPLE_PRODUCT_DB if p['type'] == product_type]
    skin = (user_info or {}).get('skin_type', '').lower()
    if skin:
        picks = [p for p in picks if skin in (', '.join(p.get('suitable_for', [])).lower()) or 'sensitive' in p.get('suitable_for', [])]
    return picks[:3]

def analyze_with_llm(mode, product_type, ingredients_text, user_info):
    if not GEMINI_AVAILABLE or not GEMINI_API_KEY:
        return {"error": "Gemini not available or API key missing."}

    try:
        # Use the stable Gemini model
        model = genai.GenerativeModel("models/gemini-2.5-pro")
        # If you want faster responses, use:
        # model = genai.GenerativeModel("models/gemini-2.5-flash")

        prompt = build_prompt(mode, product_type, ingredients_text, user_info)
        response = model.generate_content(prompt)
        output = response.text
        return safe_json_parse(output) or {"raw": output}
    except Exception as e:
        return {"error": f"Gemini call failed: {str(e)}"}

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Ingredient Analyzer", layout="wide")
st.title("🧪 Ingredient Analyzer — Upload package image & get a smart breakdown")
st.markdown(
    "Upload a product image (ingredients panel). The app OCRs the image, extracts the ingredient list, "
    "then asks Gemini to analyze safety, side effects and recommend alternatives after asking follow-ups."
)
warn_missing_deps()

with st.sidebar:
    st.header("Analysis options")
    mode = st.radio("Response mode:", [
        "ELI5 (child)", "Doctor", "Researcher", "Customer", "Seller", "Dermatologist", "Formulator", "Regulatory Expert"
    ])
    product_type = st.selectbox("Product type:", ["skincare", "food", "medicine"], index=0)
    

col1, col2 = st.columns([1, 1])

with col1:
    uploaded = st.file_uploader("Upload product image (jpg/png)", type=["png", "jpg", "jpeg"])
    if uploaded:
        image = Image.open(uploaded)
        st.image(image, caption="Uploaded image", use_container_width=True)
        if st.button("Run OCR and extract ingredients"):
            with st.spinner("Running OCR..."):
                ocr_text = extract_text_from_image(image)
                if not ocr_text:
                    st.error("No text detected. Check image or OCR installation.")
                else:
                    st.success("OCR completed — edit text if needed below.")
                    st.session_state['ocr_text'] = ocr_text
    else:
        st.info("Tip: take a close, well-lit photo of the ingredients panel (avoid reflections).")

with col2:
    ingredients_text = st.text_area("Extracted / edited ingredient list", value=st.session_state.get('ocr_text', ''), height=220)
    st.caption("Fix OCR mistakes here before analysis.")

    st.markdown("---")
    st.subheader("Optional: Basic user info for personalized recommendations")
    with st.form(key='user_info_form'):
        age = st.number_input("Age", min_value=0, max_value=120, value=30)
        skin_type = st.selectbox("Skin type (if skincare):", ["", "oily", "dry", "combination", "sensitive", "normal"]) if product_type == 'skincare' else ''
        known_conditions = st.text_input("Known allergies / diseases (comma separated)")
        submit_user = st.form_submit_button("Save info")
        if submit_user:
            st.session_state['user_info'] = {"age": age, "skin_type": skin_type, "known_conditions": known_conditions}
            st.success("Saved user info — will be used for recommendations.")

    if st.button("Analyze ingredient list"):
        if not ingredients_text.strip():
            st.error("Please provide (or extract) an ingredient list to analyze.")
        else:
            with st.spinner("Analyzing with Gemini — please wait..."):
                user_info_for_llm = st.session_state.get('user_info', {})
                result = analyze_with_llm(mode, product_type, ingredients_text, user_info_for_llm)
                st.session_state['last_result'] = result

# -----------------------------
# Render results
# -----------------------------
result = st.session_state.get('last_result')
if result:
    if 'error' in result:
        st.error(f"Analysis error: {result['error']}")
        if 'raw' in result:
            st.code(result['raw'][:1000])
    else:
        st.markdown("### 📝 Analysis Summary")
        st.success(result.get('summary', '—'))

        harm = int(result.get('harm_score', 0))
        st.progress(min(max(harm, 0), 100))
        st.write(f"**Harm score:** {harm}/100")

        st.markdown("---")
        st.markdown("#### Detailed Explanation")
        st.write(result.get('details', 'No details provided.'))

        side = result.get('side_effects', [])
        if side:
            st.markdown("**⚠️ Possible Side Effects**")
            for s in side:
                st.write(f"- {s}")

        followups = result.get('followups', [])
        if followups:
            st.markdown("---")
            st.markdown("#### Follow-up Questions")

            answers = {}
            with st.form(key='followup_form'):
                for i, q in enumerate(followups, 1):
                    st.write(f"**Q{i}. {q}**")
                    answers[q] = st.text_area(f"Answer to Q{i}", height=60)

                submit_fu = st.form_submit_button("Submit answers")
                if submit_fu:
                    ui = st.session_state.get('user_info', {})
                    ui['followup_answers'] = answers
                    st.session_state['user_info'] = ui

                    st.success("Answers saved — regenerating with Gemini...")
                    recalc = analyze_with_llm(
                        mode,
                        product_type,
                        ingredients_text,
                        st.session_state['user_info']
                    )
                    st.session_state['last_result'] = recalc
                    st.rerun()

        recs_llm = result.get('recommendations', [])
        if recs_llm:
            st.markdown("---")
            st.markdown("#### ✅ Recommendations Suggested by Model")
            for item in recs_llm:
                if isinstance(item, dict):
                    st.write(f"**{item.get('name', 'Unknown')}** — {item.get('why', '')}")
                else:
                    st.write(f"- {item}")

        st.download_button("📥 Download analysis (JSON)", data=json.dumps(result, indent=2), file_name='analysis.json')

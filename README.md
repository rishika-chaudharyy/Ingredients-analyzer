# 🧾 Ingredients Analyzer – AI-Powered Product Safety Tool

An AI-powered Python app that extracts ingredients from **food, medicines, and skincare** labels using OCR, lets users **edit the extracted list**, and analyzes it via **Gemini API** to provide:
- Harmfulness scale & side-effect risks
- Personalized recommendations (skin type, diet, conditions)
- Safer product alternatives
- **Downloadable JSON report** of the full analysis
- Dynamic follow-up Q&A to refine suggestions

---

## 📦 Project Structure
```
.
├── ingredients_analyzer_app.py   # Main app entry (API/server/CLI)
├── models.py                     # Data models / schemas
├── requirements.txt              # Python dependencies
├── .env                          # Environment variables (NOT committed)
└── venv/                         # Local virtual environment (NOT committed)
```

---

## 🛠️ Requirements
- Python 3.9+ (3.10 recommended)
- A Google **Gemini** API key (or your chosen LLM provider)
- (Optional) Tesseract installed if you use system OCR

---

## ⚙️ Setup

### 1) Create & Activate Virtual Environment
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### 2) Install Dependencies
```bash
pip install -r requirements.txt
```

### 3) Environment Variables
Create a `.env` file in the project root:
```
GEMINI_API_KEY=your_key_here
PORT=8000
```

> 🔐 **Security**: `.env` must **not** be committed. See `.gitignore` below.

---

## ▶️ Run
```bash
python ingredients_analyzer_app.py
# OR (if FastAPI)
uvicorn ingredients_analyzer_app:app --host 0.0.0.0 --port 8000 --reload
```

Visit: `http://localhost:8000`

---

## 📊 Example JSON Output
```json
{
  "product": "Face Cream",
  "ingredients": ["Parabens", "Fragrance", "Aloe Vera"],
  "analysis": {
    "harmfulness_score": 7.5,
    "side_effects": ["Irritation", "Hormonal impact"],
    "alternatives": ["Paraben-free cream"]
  }
}
```

---

## 📄 .gitignore
```
venv/
.env
__pycache__/
*.pyc
*.pyo
*.log
.DS_Store
.vscode/
.idea/
```

---

## 👤 Author
**Rishika Chaudhary**  
[LinkedIn](https://www.linkedin.com/in/rishika-chaudharyy/) • [GitHub](https://github.com/rishika-chaudharyy)

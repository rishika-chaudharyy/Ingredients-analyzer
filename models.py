import os
import google.generativeai as genai
from dotenv import load_dotenv

# Load .env file
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found in .env file")

# Configure Gemini
genai.configure(api_key=api_key)

# List all available models
print("Available Gemini models:\n")
for m in genai.list_models():
    print(f"ID: {m.name}")
    print(f"  Supported methods: {m.supported_generation_methods}")
    print("-" * 40)

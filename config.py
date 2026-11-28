"""Paths and model names shared by ingestion, retrieval, generation and the web app."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"            # uploaded documents
FIGURE_DIR = BASE_DIR / "figures"       # rendered figures and uploaded images
CACHE_DIR = BASE_DIR / "cache"          # cached figure descriptions
STATIC_DIR = BASE_DIR / "static"        # web frontend
STATE_FILE = BASE_DIR / "app_state.json"

# Groq free tier (GROQ_API_KEY in .env).
TEXT_MODEL = "openai/gpt-oss-20b"       # answers from text-only evidence
VISION_MODEL = "qwen/qwen3.8-27b"       # describes images; answers when figures are retrieved

PDF_TYPES = {".pdf"}
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp"}

for folder in (DATA_DIR, FIGURE_DIR, CACHE_DIR):
    folder.mkdir(exist_ok=True)

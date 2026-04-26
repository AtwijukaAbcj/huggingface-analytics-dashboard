import os
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://postgres:postgres@localhost:5432/hf_bonus_assignment",
)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
HF_TOKEN = os.getenv("HF_TOKEN")

DEFAULT_TAGS = [
    "text-generation",
    "image-text-to-text",
    "text-classification",
    "question-answering",
    "automatic-speech-recognition",
]

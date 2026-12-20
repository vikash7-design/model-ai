from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = str(BASE_DIR / "model")
PROFILE_PATH = str(BASE_DIR / "profile.json")
MAX_NEW_TOKENS = 200

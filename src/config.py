"""Configuration loader — reads .env and exposes paths and constants."""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

PROJECT_BASE_DIR = Path(os.getenv("PROJECT_BASE_DIR", "."))
CHBMIT_RAW_DIR   = Path(os.getenv("CHBMIT_RAW_DIR",   PROJECT_BASE_DIR / "chbmit"))
TUSZ_RAW_DIR     = Path(os.getenv("TUSZ_RAW_DIR",     PROJECT_BASE_DIR / "TUSZ"))
DATASETS_DIR     = Path(os.getenv("DATASETS_DIR",     PROJECT_BASE_DIR / "datasets"))
RESULTS_DIR      = Path(os.getenv("RESULTS_DIR",      PROJECT_BASE_DIR / "results"))

RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))
TUSZ_SPLIT  = os.getenv("TUSZ_SPLIT", "train")

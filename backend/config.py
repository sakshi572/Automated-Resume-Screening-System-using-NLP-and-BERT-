"""Central configuration for paths, upload rules, and scoring weights.

Keeping all tunable constants in one module makes the project easy to
understand, test, and explain during a project viva.
"""

from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent.parent

# Data & model paths
DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_PATH: Path = DATA_DIR / "raw" / "Resume.csv"
PROCESSED_DATA_PATH: Path = DATA_DIR / "processed" / "resumes_cleaned.csv"
SAMPLES_DIR: Path = DATA_DIR / "samples"

MODELS_DIR: Path = BASE_DIR / "models"
CATEGORY_MODEL_PATH: Path = MODELS_DIR / "category.joblib"
METRICS_PATH: Path = MODELS_DIR / "metrics.json"
CONFUSION_MATRIX_PATH: Path = MODELS_DIR / "confusion_matrix.png"

DB_PATH: Path = DATA_DIR / "screening.db"
SKILLS_FILE: Path = Path(__file__).resolve().parent / "skills.json"
FRONTEND_DIR: Path = BASE_DIR / "frontend"

# Upload validation rules
ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".txt"})
MAX_FILE_SIZE_BYTES: int = 5 * 1024 * 1024  # 5 MB
MAX_FILES_PER_SCREENING: int = 50

# Scoring weights (must sum to 100)
WEIGHT_SKILLS: float = 50.0
WEIGHT_SIMILARITY: float = 25.0
WEIGHT_EXPERIENCE: float = 15.0
WEIGHT_CERTIFICATIONS: float = 10.0

# Semantic matching settings
EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_WORD_SIZE: int = 180
CHUNK_WORD_OVERLAP: int = 40

# Reproducibility
RANDOM_SEED: int = 42

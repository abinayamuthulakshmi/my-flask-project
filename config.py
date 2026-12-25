"""Configuration settings for AgriSmart AI."""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


class Config:
    """Base application configuration loaded from environment variables."""

    BASE_DIR = BASE_DIR
    SECRET_KEY = os.getenv("SECRET_KEY", "agrismart-dev-secret-change-in-production")

    # Database configuration ("sqlite" or "mysql")
    DB_BACKEND = os.getenv("DB_BACKEND", "sqlite").strip().lower()
    SQLITE_DB_PATH = str(BASE_DIR / os.getenv("SQLITE_DB_PATH", "database/agrismart.db"))

    MYSQL_HOST = os.getenv("MYSQL_HOST", "127.0.0.1")
    MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306"))
    MYSQL_USER = os.getenv("MYSQL_USER", "root")
    MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
    MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "agrismart_ai")

    # Upload & file validation settings
    UPLOAD_FOLDER = str(BASE_DIR / os.getenv("UPLOAD_FOLDER", "static/uploads"))
    MAX_CONTENT_LENGTH = int(os.getenv("MAX_CONTENT_LENGTH_MB", "16")) * 1024 * 1024
    ALLOWED_EXTENSIONS = {
        "png", "jpg", "jpeg", "webp", "bmp", "gif",
        "tif", "tiff", "jfif", "ico", "avif", "heic", "heif",
    }

    # AI model & prediction thresholds
    MODEL_PATH = str(BASE_DIR / os.getenv("MODEL_PATH", "models/agrismart_mobilenetv2.keras"))
    TFLITE_MODEL_PATH = str(BASE_DIR / os.getenv("TFLITE_MODEL_PATH", "models/agrismart_mobilenetv2.tflite"))
    CLASS_INDICES_PATH = str(BASE_DIR / os.getenv("CLASS_INDICES_PATH", "models/class_indices.json"))
    MODELS_DIR = BASE_DIR / "models"
    IMAGE_SIZE = (224, 224)

    # Below CONFIDENCE_THRESHOLD -> uncertain / potentially unsupported crop warning
    # Below LOW_CONFIDENCE_THRESHOLD -> low-confidence caution banner
    CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.65"))
    LOW_CONFIDENCE_THRESHOLD = float(os.getenv("LOW_CONFIDENCE_THRESHOLD", "0.75"))

    # OpenCV image quality validation thresholds
    MIN_IMAGE_WIDTH = int(os.getenv("MIN_IMAGE_WIDTH", "100"))
    MIN_IMAGE_HEIGHT = int(os.getenv("MIN_IMAGE_HEIGHT", "100"))
    BLUR_LAPLACIAN_THRESHOLD = float(os.getenv("BLUR_LAPLACIAN_THRESHOLD", "22.0"))
    MIN_GREEN_RATIO = float(os.getenv("MIN_GREEN_RATIO", "0.05"))

    # Localization (English, Tamil, Hindi)
    SUPPORTED_LANGUAGES = ("en", "ta", "hi")
    DEFAULT_LANGUAGE = os.getenv("DEFAULT_LANGUAGE", "en")

    # Session security
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"

    @staticmethod
    def ensure_directories() -> None:
        """Create required runtime directories if they do not exist."""
        for rel_path in (
            "database",
            "models",
            "static/uploads",
            "static/images",
            "static/css",
            "static/js",
            "templates",
            "routes",
            "services",
            "ai",
        ):
            (BASE_DIR / rel_path).mkdir(parents=True, exist_ok=True)


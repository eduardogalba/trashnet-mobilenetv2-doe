from pathlib import Path
import os

CLASSES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
IMAGE_SIZE = (224, 224)
MODEL_PATH = Path(os.getenv("TRASHNET_MODEL_PATH", "/app/models/final/mobilenetv2_t06.keras"))
EXPECTED_MODEL_SHA256 = "4b19c2bc8247a5b72aea589bd2f4eb98c92876fd60dacc7be64dc9a56e10cd20"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

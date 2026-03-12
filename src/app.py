from flask import Flask, request, jsonify
import os
import tempfile
import joblib
import numpy as np
import dotenv

#Load environment variables from .env
dotenv.load_dotenv()

# Import your pipeline
from main import run_pipeline

app = Flask(__name__)

# Load your ML model once at startup
MODEL_PATH = "speech_quality_xgb_model.pkl"
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Missing ML model at {MODEL_PATH}")
ml_model = joblib.load(MODEL_PATH)

# Gemini API Key (set env variable or replace here)
GEMINI_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_KEY:
    raise RuntimeError("Missing GEMINI_API_KEY. Set it as env variable or hardcode in app.py")

@app.route("/analyze", methods=["POST"])
def analyze_audio():
    """
    Endpoint: POST /analyze
    Form-data: file=<audiofile.wav>
    Returns: JSON { transcript, ml_score, fluency_report, stutters, final_score, gemini_feedback }
    """
    if "file" not in request.files:
        return jsonify(error="No file uploaded"), 400
    audio = request.files["file"]
    if audio.filename == "":
        return jsonify(error="Empty filename"), 400

    # Save to temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        audio.save(tmp.name)
        tmp_path = tmp.name

    try:
        # Run your pipeline
        results = run_pipeline(tmp_path, MODEL_PATH, GEMINI_KEY)

        # Convert numpy values to Python scalars for JSON serialization
        def convert(o):
            if isinstance(o, (np.float32, np.float64)):
                return float(o)
            if isinstance(o, (np.int32, np.int64)):
                return int(o)
            return o

        return jsonify({k: convert(v) if not isinstance(v, (dict, list)) else v
                        for k, v in results.items()})
    finally:
        os.remove(tmp_path)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)

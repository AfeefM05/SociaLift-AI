import os
import re
import numpy as np
import pandas as pd
import librosa
import whisper
from rapidfuzz import fuzz
import joblib
import requests
import google.generativeai as genai
from dotenv import load_dotenv
load_dotenv()

# -------------------------------
# Feature Extraction
# -------------------------------
def extract_features(file_path):
    y, sr = librosa.load(file_path, sr=None)
    features = {}
    f0, voiced_flag, voiced_probs = librosa.pyin(y, fmin=80, fmax=400)
    features['f0_mean'] = np.nanmean(f0) if np.any(f0) else 0
    features['f0_std'] = np.nanstd(f0) if np.any(f0) else 0
    features['f0_range'] = (np.nanmax(f0) - np.nanmin(f0)) if np.any(f0) else 0
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    features['spectral_centroid_mean'] = np.mean(spectral_centroid)
    features['spectral_centroid_std'] = np.std(spectral_centroid)
    spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    features['spectral_rolloff_mean'] = np.mean(spectral_rolloff)
    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    features['spectral_bandwidth_mean'] = np.mean(spectral_bandwidth)
    rms = librosa.feature.rms(y=y)
    features['rms_mean'] = np.mean(rms)
    features['rms_std'] = np.std(rms)
    zcr = librosa.feature.zero_crossing_rate(y)
    features['zcr_mean'] = np.mean(zcr)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    for i in range(1, 13):
        features[f'mfcc{i}_mean'] = np.mean(mfccs[i])
        features[f'mfcc{i}_std'] = np.std(mfccs[i])
    stft = librosa.stft(y)
    magnitude = np.abs(stft)
    harmonic, percussive = librosa.decompose.hpss(magnitude)
    features['hnr_approx'] = np.mean(harmonic) / (np.mean(percussive) + 1e-10)
    spectral_flatness = librosa.feature.spectral_flatness(y=y)
    features['spectral_flatness_mean'] = np.mean(spectral_flatness)
    return features


def build_feature_df(features):
    order = [
        'f0_mean','f0_std','f0_range',
        'spectral_centroid_mean','spectral_centroid_std',
        'spectral_rolloff_mean','spectral_bandwidth_mean',
        'rms_mean','rms_std','zcr_mean'
    ]
    for i in range(1, 13):
        order.append(f'mfcc{i}_mean')
        order.append(f'mfcc{i}_std')
    order += ['hnr_approx','spectral_flatness_mean']
    return pd.DataFrame([features])[order]

# -------------------------------
# Whisper Speech-to-Text
# -------------------------------
def transcribe_audio(audio_path, model_name="base"):
    model = whisper.load_model(model_name)
    return model.transcribe(audio_path)

# -------------------------------
# Grammar & Fluency Analysis
# -------------------------------
def speech_fluency_analyzer(text, language='en-US', max_penalty=50):
    if not text.strip():
        return {'fluency_score':0,'total_fillers':0,'filler_breakdown':{},'total_stutters':0}
    
    url = "https://api.languagetoolplus.com/v2/check"
    data = {
        'text': text,'language':language,
        'enabledOnly':'false','level':'default'
    }
    try:
        resp = requests.post(url, data=data, timeout=15)
        matches = resp.json().get('matches', [])
    except:
        matches = []
    
    words = re.findall(r'\b\w+\b', text.lower())
    filler_words = ['um','uh','ah','er','like','you know','so','actually','basically','right','well']
    filler_counts = {fw:text.lower().count(fw) for fw in filler_words}
    total_fillers = sum(filler_counts.values())
    
    repeated = []
    prev = None
    for w in words:
        if w == prev and w not in ['i','a','the','and','or','but']:
            repeated.append(w)
        prev = w
    total_stutters = len(repeated)
    
    filler_penalty = min(total_fillers*5, max_penalty/2)
    stutter_penalty = min(total_stutters*10, max_penalty/2)
    fluency_score = max(0, 100 - (filler_penalty+stutter_penalty))
    
    return {
        'fluency_score':fluency_score,
        'total_fillers':total_fillers,
        'filler_breakdown':{k:v for k,v in filler_counts.items() if v>0},
        'total_stutters':total_stutters
    }

# -------------------------------
# Stutter Detection from segments
# -------------------------------
def detect_stutter_from_segments(result, threshold=85):
    stutters = []
    prev_word, prev_time = None, None
    for seg in result['segments']:
        words = seg['text'].lower().split()
        step = (seg['end']-seg['start'])/max(1,len(words))
        for i,w in enumerate(words):
            t = seg['start']+i*step
            if prev_word and fuzz.ratio(prev_word,w)>=threshold:
                if prev_time and (t-prev_time)<5:
                    stutters.append({'word':w,'time':t})
            prev_word, prev_time = w,t
    return stutters

# -------------------------------
# Weighted Score
# -------------------------------
def compute_final_score(ml_score, fluency_score, fillers, stutters,
                        w_ml=0.5, w_fluency=0.5, filler_pen=1.5, stutter_pen=2.5):
    base = w_ml*ml_score + w_fluency*fluency_score
    penalty = fillers*filler_pen + stutters*stutter_pen
    return max(0, min(100, base-penalty))

# -------------------------------
# Gemini Feedback
# -------------------------------
def gemini_feedback(api_key, transcript, ml_score, fluency_score, final_score, details):
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-1.5-flash")
    prompt = f"""
You are a speech coach. 
Transcript: {transcript[:1000]}

Scores:
- ML Acoustic Score: {ml_score}
- Fluency Score: {fluency_score}
- Final Weighted Score: {final_score}

Details: {details}

Please give:
1. A short constructive review
2. Top 3 improvement tips
3. A daily practice routine
4. One motivational closing line
"""
    resp = model.generate_content(prompt)
    return resp.text

# -------------------------------
# Main Pipeline
# -------------------------------
def run_pipeline(audio_path, model_path, gemini_api_key):
    # Extract acoustic features & ML score
    feats = extract_features(audio_path)
    X = build_feature_df(feats)
    model = joblib.load(model_path)
    ml_score = float(model.predict(X)[0])
    
    # Whisper transcription
    stt = transcribe_audio(audio_path)
    transcript = stt['text']
    
    # Fluency check
    flu = speech_fluency_analyzer(transcript)
    
    # Segment-based stutters
    stut_events = detect_stutter_from_segments(stt)
    
    # Final score
    final_score = compute_final_score(
        ml_score, flu['fluency_score'],
        flu['total_fillers'], len(stut_events)
    )
    
    # Gemini insights
    feedback = gemini_feedback(
        gemini_api_key, transcript, ml_score, flu['fluency_score'],
        final_score, {'fillers':flu['filler_breakdown'],'stutters':len(stut_events)}
    )
    
    return {
        'transcript':transcript,
        'ml_score':ml_score,
        'fluency_report':flu,
        'stutters':stut_events,
        'final_score':final_score,
        'gemini_feedback':feedback
    }

# Example usage
if __name__ == "__main__":
    AUDIO_FILE = "test.wav"
    MODEL_PATH = "speech_quality_xgb_model.pkl"
    GEMINI_KEY = os.getenv("GEMINI_API_KEY")
    
    results = run_pipeline(AUDIO_FILE, MODEL_PATH, GEMINI_KEY)
    print("Transcript:", results['transcript'])
    print("Scores:", results['ml_score'], results['fluency_report'], results['final_score'])
    print("\nFeedback:\n", results['gemini_feedback'])

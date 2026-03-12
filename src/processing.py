import librosa
import numpy as np
import pandas as pd
import os
import scipy.signal  # For filtering in augmentation
import soundfile as sf  # For saving augmented audios temporarily

# Function to extract features (unchanged from previous)
def extract_features(file_path):
    try:
        y, sr = librosa.load(file_path, sr=None)
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None

    features = {}

    # F0 (pitch) statistics
    f0, voiced_flag, voiced_probs = librosa.pyin(y, fmin=80, fmax=400)
    features['f0_mean'] = np.nanmean(f0) if np.any(f0) else 0
    features['f0_std'] = np.nanstd(f0) if np.any(f0) else 0
    features['f0_range'] = (np.nanmax(f0) - np.nanmin(f0)) if np.any(f0) else 0

    # Spectral features
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    features['spectral_centroid_mean'] = np.mean(spectral_centroid)
    features['spectral_centroid_std'] = np.std(spectral_centroid)

    spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    features['spectral_rolloff_mean'] = np.mean(spectral_rolloff) 

    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    features['spectral_bandwidth_mean'] = np.mean(spectral_bandwidth)

    # Energy features
    rms = librosa.feature.rms(y=y)
    features['rms_mean'] = np.mean(rms)
    features['rms_std'] = np.std(rms)

    zcr = librosa.feature.zero_crossing_rate(y)
    features['zcr_mean'] = np.mean(zcr)

    # MFCCs (skip 0th)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    for i in range(1, 13):
        features[f'mfcc{i}_mean'] = np.mean(mfccs[i])
        features[f'mfcc{i}_std'] = np.std(mfccs[i])

    # Voice quality features
    stft = librosa.stft(y)
    magnitude = np.abs(stft)
    harmonic, percussive = librosa.decompose.hpss(magnitude)
    features['hnr_approx'] = np.mean(harmonic) / (np.mean(percussive) + 1e-10)

    spectral_flatness = librosa.feature.spectral_flatness(y=y)
    features['spectral_flatness_mean'] = np.mean(spectral_flatness)

    return features

# Updated augmentation functions with intensity levels (0-1 scale, where 1 is severe)
def add_tremor(y, sr, intensity=1.0):
    time = np.arange(len(y)) / sr
    tremor = intensity * 0.1 * np.sin(2 * np.pi * 6 * time)  # Adjustable tremor
    return y * (1 + tremor)

def reduce_volume(y, intensity=1.0):
    return y * (1 - intensity * 0.6)  # From slight dip to major reduction

def add_noise(y, intensity=1.0):
    noise = np.random.normal(0, intensity * 0.05, len(y))
    return y + noise

def add_pauses(y, sr, intensity=1.0):
    pause_duration = intensity * 1.0  # Up to 1s pauses
    num_pauses = int(intensity * 5)  # Up to 5 pauses
    pause_samples = int(pause_duration * sr)
    for _ in range(num_pauses):
        start = np.random.randint(0, len(y) - pause_samples)
        y[start:start + pause_samples] = 0
    return y

# Function to create variants at different degradation levels
def create_augmented_variants(file_path, output_dir):
    y, sr = librosa.load(file_path, sr=None)
    base_name = os.path.basename(file_path).split('.')[0]
    
    variants = []
    levels = [
        (0.25, 75, 'mild'),    # Score 75
        (0.5, 50, 'moderate'), # Score 50
        (0.75, 25, 'heavy'),   # Score 25
        (1.0, 0, 'extreme')    # Score 0
    ]
    
    for intensity, score, level in levels:
        # Apply all augmentations at this intensity
        aug_y = add_tremor(y.copy(), sr, intensity)
        aug_y = reduce_volume(aug_y, intensity)
        aug_y = add_noise(aug_y, intensity)
        aug_y = add_pauses(aug_y, sr, intensity)
        
        aug_path = os.path.join(output_dir, f'{base_name}_{level}.wav')
        sf.write(aug_path, aug_y, sr)
        variants.append((aug_path, score))
    
    return variants

# Main dataset creation with regression scores
def build_dataset(audio_dir='audios', output_csv='speech_dataset_regression.csv', temp_aug_dir='augmented_audios'):
    if not os.path.exists(temp_aug_dir):
        os.makedirs(temp_aug_dir)
    
    audio_files = [os.path.join(audio_dir, f) for f in os.listdir(audio_dir) if f.endswith('.wav')]
    if len(audio_files) != 7:
        print(f"Warning: Found {len(audio_files)} files instead of 7.")
    
    data = []
    
    for file_path in audio_files:
        print(f"Processing original: {file_path}")
        
        features = extract_features(file_path)
        if features is None:
            continue
        gender = 'male' if '-M' in os.path.basename(file_path) else 'female'
        features.update({
            'file_name': os.path.basename(file_path),
            'gender': gender,
            'quality_score': 100,  # Perfect score for originals
            'degradation_level': 'none'
        })
        data.append(features)
        
        # Create and process variants
        variants = create_augmented_variants(file_path, temp_aug_dir)
        for var_path, score in variants:
            print(f"Processing augmented: {var_path} (score: {score})")
            var_features = extract_features(var_path)
            if var_features is None:
                continue
            level = os.path.basename(var_path).split('_')[-1].split('.')[0]
            var_features.update({
                'file_name': os.path.basename(var_path),
                'gender': gender,
                'quality_score': score,
                'degradation_level': level
            })
            data.append(var_features)
            os.remove(var_path)  # Clean up
    
    df = pd.DataFrame(data)
    df.to_csv(output_csv, index=False)
    print(f"Dataset saved to {output_csv}. Shape: {df.shape}")
    return df

# Run it
if __name__ == "__main__":
    dataset = build_dataset(audio_dir='audios', output_csv='speech_dataset_regression.csv')
    print(dataset.head())

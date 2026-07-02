
import joblib
import numpy as np
import librosa

model = joblib.load("model.pkl")

def extract_features(file_path):
    audio, sr = librosa.load(file_path, sr=22050)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    return np.mean(mfcc.T, axis=0)

def predict(file_path):
    features = extract_features(file_path).reshape(1, -1)
    pred = model.predict(features)[0]
    labels = {0:"kick",1:"snare",2:"hihat"}
    return labels[pred]

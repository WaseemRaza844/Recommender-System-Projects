import os
import zipfile
import requests
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import random
import time
import joblib

# Set global matplotlib DPI
def set_plotting(dpi=300):
    mpl.rcParams['figure.dpi'] = dpi
    mpl.rcParams['savefig.dpi'] = dpi

# Download and cache data
def ensure_data(url: str, project_id: str, extract=True) -> Path:
    data_dir = Path('./data')
    data_dir.mkdir(exist_ok=True)
    fname = url.split('/')[-1]
    cached = data_dir / f'{project_id}-{fname}'
    extracted = data_dir / f'{project_id}-extracted'
    if cached.exists():
        print(f"Reusing cached file: {cached}")
    else:
        print(f"Downloading {url} to {cached}")
        r = requests.get(url, stream=True)
        with open(cached, 'wb') as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
    if extract and str(cached).endswith('.zip'):
        if not extracted.exists():
            print(f"Extracting {cached} to {extracted}")
            with zipfile.ZipFile(cached, 'r') as zip_ref:
                zip_ref.extractall(extracted)
        else:
            print(f"Reusing extracted folder: {extracted}")
        return extracted
    return cached

# Ranking metrics
def recall_at_k(ranked, ground_truth, k=10):
    hits = sum([1 for item in ranked[:k] if item in ground_truth])
    return hits / min(len(ground_truth), k)

def precision_at_k(ranked, ground_truth, k=10):
    hits = sum([1 for item in ranked[:k] if item in ground_truth])
    return hits / k

def map_at_k(ranked, ground_truth, k=10):
    score = 0.0
    hits = 0
    for i, item in enumerate(ranked[:k]):
        if item in ground_truth:
            hits += 1
            score += hits / (i + 1)
    return score / min(len(ground_truth), k) if ground_truth else 0.0

def ndcg_at_k(ranked, ground_truth, k=10):
    dcg = 0.0
    for i, item in enumerate(ranked[:k]):
        if item in ground_truth:
            dcg += 1 / np.log2(i + 2)
    idcg = sum([1 / np.log2(i + 2) for i in range(min(len(ground_truth), k))])
    return dcg / idcg if idcg > 0 else 0.0

def coverage(recommendations, all_items):
    recommended_items = set()
    for recs in recommendations.values():
        recommended_items.update(recs)
    return len(recommended_items) / len(all_items)

# Timer context manager
class Timer:
    def __init__(self, msg):
        self.msg = msg
    def __enter__(self):
        self.start = time.time()
        print(f"[Timer] {self.msg}...")
        return self
    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = time.time() - self.start
        print(f"[Timer] {self.msg} finished in {elapsed:.2f}s")

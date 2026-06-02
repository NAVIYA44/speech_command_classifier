import os
import json
import torch
from typing import Dict, List, Tuple, Any
from model import CommandClassifier
from evaluate import evaluate_classifier

def run_pipeline() -> None:
    """
    Integrates all components: data generation, training, and evaluation.
    This serves as the main entry point for the full pipeline.
    """
    print("--- Starting End-to-End Command Classifier Pipeline ---")
    
    # Paths
    base_dir = r"C:\Users\navya\.gemini\antigravity\scratch\speech_command_classifier"
    train_path = os.path.join(base_dir, "data", "train_full.json")
    oos_path = os.path.join(base_dir, "data", "oos.json")
    
    # 1. Initialize Classifier
    print("\n[Stage 1] Initializing Model...")
    classifier = CommandClassifier(threshold=0.5)
    
    # 2. Train (Compute Centroids)
    print("\n[Stage 2] Computing Centroids for all 14 Commands...")
    classifier.train(train_path)
    
    # 3. Evaluate
    print("\n[Stage 3] Comprehensive Evaluation...")
    evaluate_classifier(classifier, train_path, oos_path)
    
    # 4. Example Runs
    print("\n[Stage 4] Example Test Cases:")
    examples = [
        "increase the brightness",
        "turn it down",
        "start the car",
        "play next track",
        "what is the time"
    ]
    
    for text in examples:
        label, score = classifier.predict(text)
        print(f"Input: '{text}' -> Predicted: {label} (Score: {score:.4f})")

    print("\n--- Pipeline Execution Complete ---")

if __name__ == "__main__":
    run_pipeline()

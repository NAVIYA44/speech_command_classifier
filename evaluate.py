import json
import os
import torch
from typing import Dict, List, Any
from model import CommandClassifier
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd

def evaluate_classifier(classifier: CommandClassifier, test_data_path: str, oos_data_path: str) -> None:
    """
    Evaluates the classifier on clean and OOS data.
    
    Args:
        classifier: The trained CommandClassifier instance.
        test_data_path: Path to the test JSON file.
        oos_data_path: Path to the OOS JSON file.
    """
    with open(test_data_path, 'r', encoding="utf-8") as f:
        test_data = json.load(f)
    with open(oos_data_path, 'r', encoding="utf-8") as f:
        oos_data = json.load(f)

    all_data = test_data + oos_data
    y_true: List[str] = []
    y_pred: List[str] = []
    scores: List[float] = []

    print(f"Evaluating {len(all_data)} samples...")
    for item in all_data:
        text = item['text']
        true_label = item['label']
        
        pred_label, score = classifier.predict(text)
        
        y_true.append(true_label)
        y_pred.append(pred_label)
        scores.append(score)

    # Classification Report
    labels = sorted(list(set(y_true)))
    report = classification_report(y_true, y_pred, target_names=None, labels=labels)
    print("\nClassification Report:\n")
    print(report)

    # Confusion Matrix (Summary)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    df_cm = pd.DataFrame(cm, index=labels, columns=labels)
    print("\nConfusion Matrix:\n")
    print(df_cm)

if __name__ == "__main__":
    classifier = CommandClassifier(threshold=0.6)
    train_path = "C:\\Users\\navya\\.gemini\\antigravity\\scratch\\speech_command_classifier\\data\\train_core.json"
    oos_path = "C:\\Users\\navya\\.gemini\\antigravity\\scratch\\speech_command_classifier\\data\\oos.json"
    
    if os.path.exists(train_path):
        classifier.train(train_path)
        evaluate_classifier(classifier, train_path, oos_path)
    else:
        print("Required data files not found.")

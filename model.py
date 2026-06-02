import torch
from sentence_transformers import SentenceTransformer, util
import json
import os
import numpy as np
from typing import Dict, List, Tuple, Any, Optional

class CommandClassifier:
    """
    A lightweight semantic command classifier based on Sentence Transformers.
    Uses cosine similarity for classification and Out-of-Scope (OOS) rejection.
    """
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2', threshold: float = 0.5) -> None:
        """
        Initializes the classifier with a transformer model and a rejection threshold.
        
        Args:
            model_name: Name of the pre-trained SentenceTransformer model.
            threshold: Minimum cosine similarity score required for classification.
        """
        # Load the lightweight transformer model
        self.model: SentenceTransformer = SentenceTransformer(model_name)
        self.threshold: float = threshold
        self.reference_embeddings: Dict[str, torch.Tensor] = {}

    def train(self, data_path: str) -> None:
        """
        Computes reference embeddings (centroids) for each command from a JSON dataset.
        
        Args:
            data_path: Absolute path to the training JSON file.
        """
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data file not found: {data_path}")

        with open(data_path, 'r', encoding="utf-8") as f:
            dataset: List[Dict[str, str]] = json.load(f)
        
        class_samples: Dict[str, List[str]] = {}
        for item in dataset:
            label = item['label']
            text = item['text']
            if label not in class_samples:
                class_samples[label] = []
            class_samples[label].append(text)
        
        print(f"Computing embeddings for {len(class_samples)} classes...")
        for label, phrases in class_samples.items():
            embeddings = self.model.encode(phrases, convert_to_tensor=True)
            # Compute the centroid (mean embedding) for the class
            centroid = torch.mean(embeddings, dim=0)
            self.reference_embeddings[label] = centroid
            
        print("Model 'training' complete (centroids calculated).")

    def predict(self, text: str) -> Tuple[str, float]:
        """
        Predicts the command label for a given input text.
        
        Args:
            text: The input text transcription from an ASR engine.
            
        Returns:
            A tuple containing (predicted_label, confidence_score).
            If the score is below the threshold, returns ('oos', score).
        """
        embedding = self.model.encode(text, convert_to_tensor=True)
        
        best_label: str = "oos"
        max_sim: float = -1.0
        
        for label, centroid in self.reference_embeddings.items():
            similarity = util.cos_sim(embedding, centroid).item()
            if similarity > max_sim:
                max_sim = similarity
                best_label = label
        
        # OOS Rejection logic
        if max_sim < self.threshold:
            return "oos", max_sim
        
        return best_label, max_sim

    def save_centroids(self, path: str) -> None:
        """
        Saves the computed centroids to a JSON file for persistence.
        
        Args:
            path: Target path for the JSON file.
        """
        # Convert tensors to lists for JSON serialization
        serializable = {label: centroid.tolist() for label, centroid in self.reference_embeddings.items()}
        with open(path, 'w', encoding="utf-8") as f:
            json.dump(serializable, f)

if __name__ == "__main__":
    # Example usage and testing
    classifier = CommandClassifier(threshold=0.65)
    data_path = "C:\\Users\\navya\\.gemini\\antigravity\\scratch\\speech_command_classifier\\data\\train_core.json"
    
    # Check if data exists before training
    if os.path.exists(data_path):
        classifier.train(data_path)
        
        # Test cases
        test_phrases = [
            "increase the volume",
            "turn it down",
            "um, play the music",
            "what is the weather today",
            "next song please"
        ]
        
        for phrase in test_phrases:
            label, score = classifier.predict(phrase)
            print(f"Input: '{phrase}' -> Output: {label} (Score: {score:.4f})")
    else:
        print("Training data not found. Please run data_generator.py first.")

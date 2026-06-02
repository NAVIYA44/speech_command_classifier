import nlpaug.augmenter.word as naw
import nlpaug.augmenter.char as nac
import json
import os
from typing import List, Dict

class NoiseAugmenter:
    """
    Simulates ASR noise using nlpaug.
    Handles word substitutions (synonyms), deletions, and keyboard errors.
    """
    def __init__(self) -> None:
        # Synonym augmentation (simulates word substitution)
        self.syn_aug = naw.SynonymAug(aug_p=0.2)
        # Random deletion (simulates dropped words)
        self.del_aug = naw.RandomWordAug(action="delete", aug_p=0.2)
        # Keyboard augmentation (simulates misspellings/ASR character errors)
        self.key_aug = nac.KeyboardAug(aug_char_p=0.1, aug_word_p=0.1)


    def augment(self, text: str, num_variants: int = 5) -> List[str]:
        """
        Generates noisy variants of a given text.
        """
        variants: List[str] = []
        for _ in range(num_variants):
            t = text
            # Mix the augmentations
            t = self.syn_aug.augment(t)[0]
            t = self.del_aug.augment(t)[0]
            variants.append(t)
        return list(set(variants))

def augment_dataset_with_noise(input_path: str, output_path: str) -> None:
    """
    Reads a dataset and creates a noisy version for robustness testing.
    """
    augmenter = NoiseAugmenter()
    with open(input_path, 'r', encoding="utf-8") as f:
        data = json.load(f)
    
    noisy_data: List[Dict[str, str]] = []
    print(f"Augmenting {len(data)} samples with noise...")
    for item in data:
        # Keep original
        noisy_data.append(item)
        # Add noisy variants
        variants = augmenter.augment(item['text'], num_variants=2)
        for v in variants:
            noisy_data.append({"text": v, "label": item['label']})
            
    with open(output_path, 'w', encoding="utf-8") as f:
        json.dump(noisy_data, f, indent=4)
    print(f"Noisy dataset saved to {output_path}")

if __name__ == "__main__":
    base_dir = "C:\\Users\\navya\\.gemini\\antigravity\\scratch\\speech_command_classifier\\data"
    input_file = os.path.join(base_dir, "train_core.json")
    output_file = os.path.join(base_dir, "train_noisy.json")
    
    if os.path.exists(input_file):
        augment_dataset_with_noise(input_file, output_file)

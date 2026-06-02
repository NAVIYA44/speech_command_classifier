import json
import random
import os
from typing import Dict, List, Any

# Define core commands (1-10)
CORE_COMMANDS: Dict[str, List[str]] = {
    "activate_dnd": ["activate do not disturb", "turn on do not disturb", "enable do not disturb", "dnd on"],
    "deactivate_dnd": ["deactivate do not disturb", "turn off do not disturb", "disable do not disturb", "dnd off"],
    "decline_call": ["decline the call", "reject the call", "don't answer", "hang up", "ignore call"],
    "pickup_call": ["pick up the call", "answer the call", "receive the call", "get the call"],
    "play_music": ["play the music", "start the music", "resume music", "play songs"],
    "pause_music": ["pause the music", "stop the music", "pause playback", "pause"],
    "next_song": ["play the next song", "next song", "skip this track", "next track please"],
    "prev_song": ["play the previous song", "previous song", "go back a track", "previous track"],
    "increase_volume": ["increase the volume", "turn it up", "louder", "volume up", "make it louder"],
    "decrease_volume": ["decrease the volume", "turn it down", "quieter", "volume down", "lower the volume"]
}

# Define extension commands (11-14)
EXTENSION_COMMANDS: Dict[str, List[str]] = {
    "increase_brightness": ["increase the brightness", "brighter", "make it brighter", "brightness up"],
    "decrease_brightness": ["decrease the brightness", "dim the screen", "lower brightness", "brightness down"],
    "start_vehicle": ["start the vehicle", "start the car", "engine on", "turn on the engine"],
    "stop_vehicle": ["stop the vehicle", "stop the car", "engine off", "turn off the engine"]
}

# Out-of-scope examples
OOS_EXAMPLES: List[str] = [
    "what is the weather today", "navigate to home", "call mom", "hello", "hi there",
    "send a message", "tell me a joke", "open the window", "turn on the wipers",
    "how far is the gas station", "play some rock music", "who is the prime minister",
    "what time is it", "set a timer for 5 minutes", "cancel my appointment"
]

def generate_dataset(commands: Dict[str, List[str]], filename: str, augment_count: int = 20) -> None:
    """
    Generates a synthetic dataset for the given commands with basic augmentations.
    
    Args:
        commands: Dictionary mapping command labels to list of phrases.
        filename: Name of the output JSON file.
        augment_count: Number of augmented samples to generate per phrase.
    """
    dataset: List[Dict[str, str]] = []
    data_dir = "C:\\Users\\navya\\.gemini\\antigravity\\scratch\\speech_command_classifier\\data"
    
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)

    for cmd_id, phrasings in commands.items():
        for phrase in phrasings:
            # Add clean version
            dataset.append({"text": phrase, "label": cmd_id})
            
            # Simple augmentations (filler words, lowercasing, etc.)
            for _ in range(augment_count):
                words = phrase.split()
                # Filler words
                fillers = ["um", "uh", "like", "please", "hey", "car", "system"]
                if random.random() > 0.5:
                    words.insert(0, random.choice(fillers))
                if random.random() > 0.5:
                    words.append(random.choice(["please", "now"]))
                
                # Dropped words (mostly articles)
                articles = ["the", "a", "an"]
                words = [w for w in words if w.lower() not in articles or random.random() > 0.3]
                
                augmented_phrase = " ".join(words)
                dataset.append({"text": augmented_phrase, "label": cmd_id})
    
    # Save to file
    output_path = os.path.join(data_dir, filename)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=4)
    print(f"Generated {len(dataset)} examples in {output_path}")

if __name__ == "__main__":
    # Generate M1 dataset (core only)
    generate_dataset(CORE_COMMANDS, "train_core.json")
    
    # Generate OOS dataset
    oos_dataset: List[Dict[str, str]] = [{"text": phrase, "label": "oos"} for phrase in OOS_EXAMPLES]
    with open("C:\\Users\\navya\\.gemini\\antigravity\\scratch\\speech_command_classifier\\data\\oos.json", "w", encoding="utf-8") as f:
        json.dump(oos_dataset, f, indent=4)
    
    # Generate full dataset (core + extension) for later
    all_commands = {**CORE_COMMANDS, **EXTENSION_COMMANDS}
    generate_dataset(all_commands, "train_full.json")

import torch
from sentence_transformers import SentenceTransformer
import time
import os
from typing import List

def benchmark_model(model_name: str = 'all-MiniLM-L6-v2') -> None:
    """
    Benchmarks the model size and inference latency.
    """
    print(f"Benchmarking {model_name}...")
    
    # 1. Measure Size
    # Note: SentenceTransformers cache models in ~/.cache/huggingface/hub
    # We will estimate size from the loaded state dict or the hub path
    model = SentenceTransformer(model_name)
    
    # Estimate size in MB
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    size_all_mb = (param_size + buffer_size) / 1024**2
    print(f"Estimated Model Size (Float32): {size_all_mb:.2f} MB")

    # 2. Measure Latency
    sample_texts = [
        "increase the volume",
        "turn on do not disturb",
        "play the next song please",
        "decline current call",
        "start vehicle"
    ]
    
    # Warmup
    _ = model.encode(sample_texts)
    
    start_time = time.time()
    iterations = 50
    for _ in range(iterations):
        _ = model.encode(sample_texts)
    end_time = time.time()
    
    avg_latency = (end_time - start_time) / (iterations * len(sample_texts))
    print(f"Average Inference Latency (CPU): {avg_latency*1000:.2f} ms per sentence")

if __name__ == "__main__":
    benchmark_model()

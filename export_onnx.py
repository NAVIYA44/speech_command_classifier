import os
import torch
from sentence_transformers import SentenceTransformer
from onnxruntime.quantization import quantize_dynamic, QuantType

def export_and_quantize(model_name: str = 'all-MiniLM-L6-v2') -> None:
    """
    Exports the SentenceTransformer model to ONNX and applies dynamic INT8 quantization.
    """
    export_dir = r"C:\Users\navya\.gemini\antigravity\scratch\speech_command_classifier\models"
    if not os.path.exists(export_dir):
        os.makedirs(export_dir)
    
    onnx_path = os.path.join(export_dir, "model.onnx")
    quantized_path = os.path.join(export_dir, "model_quantized.onnx")

    print(f"Loading {model_name}...")
    model = SentenceTransformer(model_name)
    
    # Sentence Transformers can be exported to ONNX using Optimum or manually
    # For a simple approach, we'll use the model's underlying transformer
    print(f"Exporting to ONNX: {onnx_path}")
    
    # dummy input for export
    dummy_input = model.tokenizer("This is a dummy input", return_tensors="pt")
    
    # We use the underlying transformer model for ONNX export
    torch.onnx.export(
        model[0].auto_model,
        (dummy_input['input_ids'], dummy_input['token_type_ids'], dummy_input['attention_mask']),
        onnx_path,
        input_names=['input_ids', 'token_type_ids', 'attention_mask'],
        output_names=['last_hidden_state'],
        dynamic_axes={
            'input_ids': {0: 'batch_size', 1: 'sequence_length'},
            'token_type_ids': {0: 'batch_size', 1: 'sequence_length'},
            'attention_mask': {0: 'batch_size', 1: 'sequence_length'},
            'last_hidden_state': {0: 'batch_size', 1: 'sequence_length'}
        },
        opset_version=14
    )
    
    print(f"Applying INT8 quantization: {quantized_path}")
    quantize_dynamic(
        onnx_path,
        quantized_path,
        weight_type=QuantType.QInt8
    )
    
    # Check sizes
    original_size = os.path.getsize(onnx_path) / (1024**2)
    quantized_size = os.path.getsize(quantized_path) / (1024**2)
    print(f"Original ONNX Size: {original_size:.2f} MB")
    print(f"Quantized ONNX Size: {quantized_size:.2f} MB")

if __name__ == "__main__":
    export_and_quantize()

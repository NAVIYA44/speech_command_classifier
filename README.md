# 🗣️ Lightweight Speech Command Classifier for Edge

An offline, low-latency semantic command classifier designed for automotive and IoT cockpit applications. This system handles 10 core commands and 4 extension commands with high semantic accuracy and robustness to ASR noise.

## 🚀 Features
- **Offline Inference:** No internet or external APIs required.
- **Edge Optimized:** Quantized ONNX model fits within **22.4 MB**.
- **Low Latency:** Average inference time of **~5.7 ms** on CPU.
- **Semantic Understanding:** Powered by `all-MiniLM-L6-v2` for robust paraphrase handling.
- **Extensible:** Centroid-based similarity approach allows adding new commands without retraining.
- **Robustness:** Handles ASR filler words, dropped articles, and minor substitutions.

## 📁 Project Structure
- `model.py`: Core classifier logic with type hints.
- `pipeline.py`: End-to-end integration and evaluation pipeline.
- `data_generator.py`: Synthetic dataset generator for 14 commands.
- `noise_robustness.py`: ASR noise simulation module.
- `export_onnx.py`: Script for ONNX export and INT8 quantization.
- `models/`: Contains the exported `model_quantized.onnx`.

## 🛠️ Setup & Installation
1. **Clone the repository:**
   ```bash
   git clone <your-repo-link>
   cd speech_command_classifier
   ```
2. **Install dependencies:**
   ```bash
   pip install sentence-transformers scikit-learn onnxruntime onnx nlpaug nltk pandas
   python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4'); nltk.download('punkt'); nltk.download('averaged_perceptron_tagger_eng')"
   ```

## 📈 Running the Pipeline
To run the full data generation, model training, and evaluation suite:
```bash
python pipeline.py
```

## 📊 Evaluation Results
- **Weighted F1-Score:** 0.91
- **Model Size:** 22.37 MB
- **Avg Latency:** 5.69 ms
- **OOS Rejection:** Correctly identifies and rejects non-automotive inputs.

## 📝 Compliance
- Python 3.11+
- Full Type Hints
- Clean, documented code

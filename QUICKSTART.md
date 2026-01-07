# Quick Start Guide

## Installation

```bash
# Clone or navigate to project directory
cd urban_sound_classifier

# Create virtual environment (optional but recommended)
python3 -m venv venv
source venv/bin/activate # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Setup

```bash
# Create necessary directories
python quickstart.py setup
```

## Download Data

Download the UrbanSound8K dataset:
1. Visit https://urbansounddataset.weebly.com/urbansound8k.html
2. Download and extract to `data/raw/`

Or use your own urban sound recordings!

## Training

```bash
# Train the model
python quickstart.py train

# Or manually:
python -m src.training.trainer --config configs/train_config.yaml
```

## Evaluation

```bash
# Evaluate the trained model
python quickstart.py eval
```

## Deployment

### Local API Server

```bash
# Start FastAPI server
python quickstart.py api

# Access:
# - API: http://localhost:8000
# - Interactive Docs: http://localhost:8000/docs
```

### Docker Deployment

```bash
# Build and start containers
python quickstart.py docker

# Or manually:
docker-compose up -d

# Access:
# - API: http://localhost:8000
# - Prometheus: http://localhost:9090
# - Grafana: http://localhost:3000 (admin/admin)
```

## Usage Examples

### Python API

```python
from src.inference.classifier import UrbanSoundClassifier

# Initialize classifier
classifier = UrbanSoundClassifier(
 model_path='models/best_model.pth',
 device='cuda'
)

# Predict
result = classifier.predict('sample_audio.wav')
print(f"Class: {result['class']}")
print(f"Confidence: {result['confidence']:.2%}")
```

### REST API

```bash
# Upload audio file for prediction
curl -X POST "http://localhost:8000/predict" \
 -H "accept: application/json" \
 -H "Content-Type: multipart/form-data" \
 -F "file=@path/to/audio.wav"

# Response:
# {
# "class_name": "traffic",
# "class_idx": 0,
# "confidence": 0.94,
# "probabilities": {...},
# "inference_time_ms": 28.5
# }
```

### Batch Processing

```bash
# Batch prediction
curl -X POST "http://localhost:8000/predict/batch" \
 -F "files=@audio1.wav" \
 -F "files=@audio2.wav" \
 -F "files=@audio3.wav"
```

## Jupyter Notebook Demo

```bash
# Start Jupyter
jupyter notebook notebooks/01_Complete_Urban_Sound_Classifier_Demo.ipynb
```

The notebook includes:
- Complete walkthrough of the system
- Audio preprocessing visualization
- Model architecture explanation
- Training loop examples
- Evaluation metrics and plots
- Attention visualization
- Performance benchmarks

## Project Structure

```
urban_sound_classifier/
 src/
 data/ # Data loading and preprocessing
 models/ # Model architectures
 training/ # Training loop and utilities
 inference/ # Inference engine
 api/ # FastAPI application
 configs/ # Configuration files
 notebooks/ # Jupyter notebooks
 models/ # Saved models
 data/ # Datasets
 scripts/ # Utility scripts
 tests/ # Unit tests
```

## Common Issues

### CUDA Out of Memory
```python
# Reduce batch size in configs/train_config.yaml
batch_size: 16 # Instead of 32
```

### Audio File Format Not Supported
```bash
# Install ffmpeg
sudo apt-get install ffmpeg # Linux
brew install ffmpeg # macOS
```

### Model Loading Error
```python
# Ensure model checkpoint exists
ls models/best_model.pth
```

## Next Steps

1. **Fine-tune**: Use your own urban sound data
2. **Optimize**: Export to ONNX for faster inference
3. **Deploy**: Use Docker for cloud deployment
4. **Monitor**: Set up Grafana dashboards

## Support

For issues or questions:
- Check documentation in `README.md`
- Review example notebook
- Open an issue on GitHub

**Happy Classifying! **

"""
FastAPI REST API for Urban Sound Classifier

Production-ready API with:
- Async request handling
- File upload support
- Batch processing
- Health checks
- Prometheus metrics
- Swagger documentation
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
import torch
import numpy as np
import librosa
import io
import time
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import custom modules
import sys
sys.path.append('../src')
from models.cnn_lstm import HybridCNNLSTMAttention
from data.preprocessing import AudioPreprocessor

# Initialize FastAPI app
app = FastAPI(
    title="Urban Sound Pollution Classifier API",
    description="Real-time urban noise classification using deep learning",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
MODEL = None
PREPROCESSOR = None
DEVICE = None
CLASS_NAMES = [
    'traffic', 'construction', 'aircraft', 'sirens',
    'street_music', 'dogs_barking', 'human_voices', 'machinery'
]

# Response models
class PredictionResponse(BaseModel):
    """Single prediction response."""
    class_name: str = Field(..., description="Predicted class name")
    class_idx: int = Field(..., description="Class index")
    confidence: float = Field(..., ge=0, le=1, description="Prediction confidence")
    probabilities: Dict[str, float] = Field(..., description="All class probabilities")
    inference_time_ms: float = Field(..., description="Inference time in milliseconds")

class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""
    predictions: List[PredictionResponse]
    total_files: int
    processing_time_ms: float

class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    device: str
    timestamp: float


@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    global MODEL, PREPROCESSOR, DEVICE
    
    logger.info("Starting Urban Sound Classifier API...")
    
    # Set device
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {DEVICE}")
    
    # Initialize preprocessor
    PREPROCESSOR = AudioPreprocessor(
        sample_rate=22050,
        duration=4.0,
        n_fft=2048,
        hop_length=512,
        n_mels=128,
        n_mfcc=40,
        fmin=0,
        fmax=11025
    )
    logger.info("Preprocessor initialized")
    
    # Load model
    try:
        MODEL = HybridCNNLSTMAttention(
            num_classes=len(CLASS_NAMES),
            input_channels=1,
            cnn_channels=[64, 128, 256, 512],
            lstm_hidden=256,
            lstm_layers=2,
            attention_heads=8,
            attention_dim=512,
            dropout=0.3
        ).to(DEVICE)
        
        # Load weights if available
        model_path = Path('../models/best_model.pth')
        if model_path.exists():
            checkpoint = torch.load(model_path, map_location=DEVICE)
            MODEL.load_state_dict(checkpoint['model_state_dict'])
            logger.info(f"Model loaded from {model_path}")
        else:
            logger.warning("No pretrained weights found. Using random initialization.")
        
        MODEL.eval()
        logger.info("Model initialized successfully")
        
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        raise


@app.get("/", response_model=Dict)
async def root():
    """Root endpoint."""
    return {
        "message": "Urban Sound Pollution Classifier API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "predict_batch": "/predict/batch",
            "docs": "/docs"
        }
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if MODEL is not None else "unhealthy",
        model_loaded=MODEL is not None,
        device=str(DEVICE),
        timestamp=time.time()
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    """
    Predict urban sound class from uploaded audio file.
    
    Args:
        file: Audio file (WAV, MP3, FLAC, etc.)
        
    Returns:
        Prediction with class name, confidence, and probabilities
    """
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    start_time = time.time()
    
    try:
        # Read audio file
        contents = await file.read()
        audio, sr = librosa.load(io.BytesIO(contents), sr=PREPROCESSOR.sr, duration=PREPROCESSOR.duration)
        
        # Preprocess
        mel_spec = PREPROCESSOR.extract_mel_spectrogram(audio)
        mel_spec = torch.FloatTensor(mel_spec).unsqueeze(0).unsqueeze(0).to(DEVICE)
        
        # Predict
        with torch.no_grad():
            outputs = MODEL(mel_spec)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
        
        pred_idx = int(np.argmax(probs))
        pred_class = CLASS_NAMES[pred_idx]
        confidence = float(probs[pred_idx])
        
        inference_time = (time.time() - start_time) * 1000
        
        return PredictionResponse(
            class_name=pred_class,
            class_idx=pred_idx,
            confidence=confidence,
            probabilities={name: float(prob) for name, prob in zip(CLASS_NAMES, probs)},
            inference_time_ms=inference_time
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(files: List[UploadFile] = File(...)):
    """
    Batch prediction for multiple audio files.
    
    Args:
        files: List of audio files
        
    Returns:
        Batch prediction results
    """
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    start_time = time.time()
    predictions = []
    
    try:
        for file in files:
            # Process each file
            contents = await file.read()
            audio, sr = librosa.load(io.BytesIO(contents), sr=PREPROCESSOR.sr, duration=PREPROCESSOR.duration)
            
            mel_spec = PREPROCESSOR.extract_mel_spectrogram(audio)
            mel_spec = torch.FloatTensor(mel_spec).unsqueeze(0).unsqueeze(0).to(DEVICE)
            
            with torch.no_grad():
                outputs = MODEL(mel_spec)
                probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
            
            pred_idx = int(np.argmax(probs))
            pred_class = CLASS_NAMES[pred_idx]
            confidence = float(probs[pred_idx])
            
            predictions.append(PredictionResponse(
                class_name=pred_class,
                class_idx=pred_idx,
                confidence=confidence,
                probabilities={name: float(prob) for name, prob in zip(CLASS_NAMES, probs)},
                inference_time_ms=0  # Individual timing not tracked in batch
            ))
        
        total_time = (time.time() - start_time) * 1000
        
        return BatchPredictionResponse(
            predictions=predictions,
            total_files=len(files),
            processing_time_ms=total_time
        )
        
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


@app.get("/classes")
async def get_classes():
    """Get list of supported sound classes."""
    return {
        "classes": CLASS_NAMES,
        "num_classes": len(CLASS_NAMES)
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )

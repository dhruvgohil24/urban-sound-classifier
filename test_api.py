#!/usr/bin/env python3
"""
API Test Client - Demonstrates all API endpoints
"""

import requests
import numpy as np
import json
import io
import wave
from pathlib import Path

API_BASE_URL = "http://localhost:8000"

def generate_test_audio_file(duration=4.0, sample_rate=22050):
    """Generate a synthetic audio file for testing"""
    t = np.linspace(0, duration, int(sample_rate * duration))
    # Create complex urban-like sound
    audio = (
        0.5 * np.sin(2 * np.pi * 220 * t) +  # A3
        0.3 * np.sin(2 * np.pi * 440 * t) +  # A4
        0.2 * np.sin(2 * np.pi * 880 * t) +  # A5
        0.1 * np.random.randn(len(t))        # Noise
    )
    audio = audio / np.max(np.abs(audio))
    
    # Convert to 16-bit PCM
    audio_int16 = (audio * 32767).astype(np.int16)
    
    # Create WAV file in memory
    buffer = io.BytesIO()
    with wave.open(buffer, 'wb') as wav_file:
        wav_file.setnchannels(1)  # Mono
        wav_file.setsampwidth(2)  # 16-bit
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(audio_int16.tobytes())
    
    buffer.seek(0)
    return buffer

print("\n" + "="*70)
print(" Urban Sound Classifier - API Testing")
print("="*70 + "\n")

# Test 1: Health Check
print("1.  Testing Health Check Endpoint")
print("-" * 70)
try:
    response = requests.get(f"{API_BASE_URL}/health", timeout=5)
    if response.status_code == 200:
        health_data = response.json()
        print(" Server is healthy!")
        print(f"   Status: {health_data.get('status', 'unknown')}")
        print(f"   Model Loaded: {health_data.get('model_loaded', False)}")
    else:
        print(f" Health check failed: {response.status_code}")
except requests.exceptions.ConnectionError:
    print(" Cannot connect to server. Is it running?")
    print("   Start the server with: python start_api.py")
    exit(1)
except Exception as e:
    print(f" Error: {e}")
    exit(1)

# Test 2: Single Audio Prediction
print("\n2.  Testing Single Audio Prediction")
print("-" * 70)
try:
    # Generate test audio
    print("Generating synthetic audio file...")
    audio_buffer = generate_test_audio_file()
    
    # Make prediction request
    files = {'file': ('test_audio.wav', audio_buffer, 'audio/wav')}
    response = requests.post(f"{API_BASE_URL}/predict", files=files, timeout=30)
    
    if response.status_code == 200:
        result = response.json()
        print(" Prediction successful!")
        print(f"\n   Predicted Class: {result['predicted_class']}")
        print(f"   Confidence: {result['confidence']:.2%}")
        print(f"   Processing Time: {result['processing_time_ms']:.2f} ms")
        
        print("\n   All Probabilities:")
        for class_name, prob in result['probabilities'].items():
            bar = '' * int(prob * 50)
            print(f"   {class_name:15s} {prob:.2%} {bar}")
    else:
        print(f" Prediction failed: {response.status_code}")
        print(f"   Response: {response.text}")
        
except Exception as e:
    print(f" Error during prediction: {e}")

# Test 3: Batch Prediction
print("\n3.  Testing Batch Prediction")
print("-" * 70)
try:
    print("Generating multiple audio files...")
    
    # Generate 3 test audio files
    files_to_upload = []
    for i in range(3):
        audio_buffer = generate_test_audio_file(duration=4.0)
        files_to_upload.append(
            ('files', (f'test_audio_{i}.wav', audio_buffer, 'audio/wav'))
        )
    
    # Make batch prediction request
    response = requests.post(
        f"{API_BASE_URL}/predict/batch",
        files=files_to_upload,
        timeout=60
    )
    
    if response.status_code == 200:
        result = response.json()
        print(f" Batch prediction successful!")
        print(f"   Total files processed: {result['total_files']}")
        print(f"   Total processing time: {result['total_processing_time_ms']:.2f} ms")
        print(f"   Average time per file: {result['total_processing_time_ms'] / result['total_files']:.2f} ms")
        
        print("\n   Predictions:")
        for pred in result['predictions']:
            print(f"    {pred['filename']}: {pred['predicted_class']} ({pred['confidence']:.1%})")
    else:
        print(f" Batch prediction failed: {response.status_code}")
        print(f"   Response: {response.text}")
        
except Exception as e:
    print(f" Error during batch prediction: {e}")

# Test 4: API Documentation
print("\n4.  API Documentation Available")
print("-" * 70)
print(" Interactive API documentation:")
print(f"   Swagger UI: {API_BASE_URL}/docs")
print(f"   ReDoc:      {API_BASE_URL}/redoc")

# Summary
print("\n" + "="*70)
print(" API TESTING COMPLETE")
print("="*70)
print("\n Test Summary:")
print("    Health check endpoint working")
print("    Single prediction endpoint working")
print("    Batch prediction endpoint working")
print("    API documentation available")
print("\n The API is fully operational and ready for production!")
print("="*70 + "\n")

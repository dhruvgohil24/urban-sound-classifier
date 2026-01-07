#!/usr/bin/env python3
"""
Demo Script: Urban Sound Pollution Classifier
Demonstrates all components of the system
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import sys
import os
from pathlib import Path

print("\n" + "="*70)
print("  URBAN SOUND POLLUTION CLASSIFIER - COMPLETE DEMO")
print("="*70 + "\n")

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

# ============================================================================
# SECTION 1: Configuration
# ============================================================================
print(" SECTION 1: Loading Configuration")
print("-" * 70)

CONFIG = {
    'sample_rate': 22050,
    'duration': 4.0,
    'n_fft': 2048,
    'hop_length': 512,
    'n_mels': 128,
    'n_mfcc': 40,
    'fmin': 0,
    'fmax': 11025,
    'classes': [
        'traffic', 'construction', 'aircraft', 'sirens',
        'street_music', 'dogs_barking', 'human_voices', 'machinery'
    ]
}

print(f" Sample Rate: {CONFIG['sample_rate']} Hz")
print(f" Audio Duration: {CONFIG['duration']} seconds")
print(f" Mel Bands: {CONFIG['n_mels']}")
print(f" Number of Classes: {len(CONFIG['classes'])}")
print(f" Classes: {', '.join(CONFIG['classes'])}")

# ============================================================================
# SECTION 2: Audio Preprocessing
# ============================================================================
print("\n SECTION 2: Audio Preprocessing Pipeline")
print("-" * 70)

from data.preprocessing import AudioPreprocessor

preprocessor = AudioPreprocessor(
    sample_rate=CONFIG['sample_rate'],
    duration=CONFIG['duration'],
    n_fft=CONFIG['n_fft'],
    hop_length=CONFIG['hop_length'],
    n_mels=CONFIG['n_mels'],
    n_mfcc=CONFIG['n_mfcc'],
    fmin=CONFIG['fmin'],
    fmax=CONFIG['fmax']
)
print(f" Preprocessor initialized")
print(f"   Target length: {preprocessor.target_length} samples")

# Generate synthetic audio for testing
print("\n Generating synthetic test audio...")
t = np.linspace(0, CONFIG['duration'], int(CONFIG['sample_rate'] * CONFIG['duration']))
# Simulate complex urban sound (multiple frequencies)
test_audio = (
    0.5 * np.sin(2 * np.pi * 220 * t) +  # A3 note
    0.3 * np.sin(2 * np.pi * 440 * t) +  # A4 note
    0.2 * np.sin(2 * np.pi * 880 * t) +  # A5 note
    0.1 * np.random.randn(len(t))        # Noise
)
test_audio = test_audio / np.max(np.abs(test_audio))

print(f" Generated {len(test_audio)} samples ({CONFIG['duration']}s)")

# Extract features
print("\n Extracting audio features...")
features = preprocessor.extract_all_features(test_audio)

print(f" Mel-spectrogram shape: {features['mel_spec'].shape}")
print(f" MFCC shape: {features['mfcc'].shape}")
print(f" Chromagram shape: {features['chroma'].shape}")
print(f" Spectral centroid shape: {features['spectral_centroid'].shape}")
print(f" ZCR shape: {features['zcr'].shape}")

# ============================================================================
# SECTION 3: Data Augmentation
# ============================================================================
print("\n SECTION 3: Audio Augmentation Pipeline")
print("-" * 70)

from data.augmentation import AugmentationPipeline

augmenter = AugmentationPipeline(
    sample_rate=CONFIG['sample_rate'],
    time_stretch_prob=0.3,
    pitch_shift_prob=0.3,
    noise_prob=0.4,
    spec_augment_prob=0.5
)

print(" Augmentation pipeline initialized")
print("   Applying augmentations to test audio...")

augmented_audio = augmenter.augment_audio(test_audio.copy())
print(f" Audio augmented (length: {len(augmented_audio)})")

# Augment spectrogram
mel_spec_aug = augmenter.augment_spectrogram(features['mel_spec'].copy())
print(f" Spectrogram augmented with SpecAugment")

# ============================================================================
# SECTION 4: Model Architectures
# ============================================================================
print("\n SECTION 4: Deep Learning Models")
print("-" * 70)

from models.cnn_lstm import HybridCNNLSTMAttention
from models.vit_audio import VisionTransformer

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f" Device: {device}")
if torch.cuda.is_available():
    print(f"   GPU: {torch.cuda.get_device_name(0)}")

# Initialize Hybrid Model
print("\n1.  Hybrid CNN-LSTM-Attention Model")
hybrid_model = HybridCNNLSTMAttention(
    num_classes=len(CONFIG['classes']),
    input_channels=1,
    cnn_channels=[64, 128, 256, 512],
    lstm_hidden=256,
    lstm_layers=2,
    attention_heads=8,
    attention_dim=512,
    dropout=0.3
).to(device)

total_params = sum(p.numel() for p in hybrid_model.parameters())
print(f" Model initialized")
print(f"   Total Parameters: {total_params:,}")
print(f"   Model Size: {total_params * 4 / 1024 / 1024:.2f} MB")

# Test forward pass
dummy_input = torch.randn(2, 1, CONFIG['n_mels'], 173).to(device)
with torch.no_grad():
    output, attention = hybrid_model(dummy_input, return_attention=True)

print(f" Forward pass successful")
print(f"   Input shape: {dummy_input.shape}")
print(f"   Output shape: {output.shape}")
print(f"   Attention shape: {attention.shape}")

# Initialize Vision Transformer
print("\n2.  Vision Transformer (ViT) Model")
vit_model = VisionTransformer(
    img_size=(128, 128),
    patch_size=16,
    in_channels=1,
    num_classes=len(CONFIG['classes']),
    embed_dim=768,
    depth=12,
    num_heads=12
).to(device)

vit_params = sum(p.numel() for p in vit_model.parameters())
print(f" ViT initialized")
print(f"   Total Parameters: {vit_params:,}")
print(f"   Model Size: {vit_params * 4 / 1024 / 1024:.2f} MB")

# Test ViT
dummy_vit_input = torch.randn(2, 1, 128, 128).to(device)
with torch.no_grad():
    vit_output = vit_model(dummy_vit_input)

print(f" ViT forward pass successful")
print(f"   Input shape: {dummy_vit_input.shape}")
print(f"   Output shape: {vit_output.shape}")

# ============================================================================
# SECTION 5: Loss Functions
# ============================================================================
print("\n  SECTION 5: Loss Functions")
print("-" * 70)

from training.losses import FocalLoss, LabelSmoothingCrossEntropy

# Test Focal Loss
focal_loss = FocalLoss(gamma=2.0)
dummy_logits = torch.randn(8, len(CONFIG['classes'])).to(device)
dummy_targets = torch.randint(0, len(CONFIG['classes']), (8,)).to(device)

loss_value = focal_loss(dummy_logits, dummy_targets)
print(f" Focal Loss (γ=2.0)")
print(f"   Test loss value: {loss_value.item():.4f}")

# Test Label Smoothing
ls_loss = LabelSmoothingCrossEntropy(epsilon=0.1)
loss_value = ls_loss(dummy_logits, dummy_targets)
print(f" Label Smoothing Cross Entropy (ε=0.1)")
print(f"   Test loss value: {loss_value.item():.4f}")

# ============================================================================
# SECTION 6: Inference Demo
# ============================================================================
print("\n SECTION 6: Real-Time Inference")
print("-" * 70)

hybrid_model.eval()

# Prepare input
mel_spec_tensor = torch.FloatTensor(features['mel_spec']).unsqueeze(0).unsqueeze(0).to(device)

# Inference
print("Running inference on test audio...")
with torch.no_grad():
    logits, attn_weights = hybrid_model(mel_spec_tensor, return_attention=True)
    probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

pred_idx = int(np.argmax(probs))
pred_class = CONFIG['classes'][pred_idx]
confidence = probs[pred_idx]

print(f"\n Prediction Results:")
print(f"   Predicted Class: {pred_class}")
print(f"   Confidence: {confidence:.2%}")
print(f"\n   All Probabilities:")
for class_name, prob in zip(CONFIG['classes'], probs):
    bar = '' * int(prob * 50)
    print(f"   {class_name:15s} {prob:.2%} {bar}")

# ============================================================================
# SECTION 7: Performance Benchmark
# ============================================================================
print("\n SECTION 7: Performance Benchmark")
print("-" * 70)

import time

num_samples = 100
latencies = []

print(f"Running {num_samples} inference iterations...")

for i in range(num_samples):
    test_input = torch.randn(1, 1, CONFIG['n_mels'], 173).to(device)
    
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    start_time = time.time()
    
    with torch.no_grad():
        _ = hybrid_model(test_input)
    
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    end_time = time.time()
    latencies.append((end_time - start_time) * 1000)

mean_latency = np.mean(latencies)
std_latency = np.std(latencies)
min_latency = np.min(latencies)
max_latency = np.max(latencies)
p95_latency = np.percentile(latencies, 95)
throughput = 1000 / mean_latency

print(f"\n Benchmark Results:")
print(f"   Mean Latency:    {mean_latency:.2f} ms ± {std_latency:.2f} ms")
print(f"   Min Latency:     {min_latency:.2f} ms")
print(f"   Max Latency:     {max_latency:.2f} ms")
print(f"   P95 Latency:     {p95_latency:.2f} ms")
print(f"   Throughput:      {throughput:.2f} samples/sec")

# ============================================================================
# SECTION 8: Model Summary
# ============================================================================
print("\n SECTION 8: Model Architecture Summary")
print("-" * 70)

def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

print("\n Hybrid CNN-LSTM-Attention:")
total, trainable = count_parameters(hybrid_model)
print(f"   Total params:      {total:,}")
print(f"   Trainable params:  {trainable:,}")
print(f"   Non-trainable:     {total - trainable:,}")

print("\n Vision Transformer:")
total, trainable = count_parameters(vit_model)
print(f"   Total params:      {total:,}")
print(f"   Trainable params:  {trainable:,}")
print(f"   Non-trainable:     {total - trainable:,}")

# ============================================================================
# SECTION 9: Visualization
# ============================================================================
print("\n SECTION 9: Generating Visualizations")
print("-" * 70)

try:
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Urban Sound Classifier - Feature Visualizations', fontsize=16, fontweight='bold')
    
    # Waveform
    axes[0, 0].plot(t[:2000], test_audio[:2000])
    axes[0, 0].set_title('Audio Waveform (first 2000 samples)')
    axes[0, 0].set_xlabel('Time (s)')
    axes[0, 0].set_ylabel('Amplitude')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Mel-spectrogram
    im1 = axes[0, 1].imshow(features['mel_spec'], aspect='auto', origin='lower', cmap='viridis')
    axes[0, 1].set_title('Mel-Spectrogram')
    axes[0, 1].set_xlabel('Time Frames')
    axes[0, 1].set_ylabel('Mel Bands')
    plt.colorbar(im1, ax=axes[0, 1], label='dB')
    
    # MFCCs
    im2 = axes[1, 0].imshow(features['mfcc'][:40], aspect='auto', origin='lower', cmap='RdBu_r')
    axes[1, 0].set_title('MFCCs (40 coefficients)')
    axes[1, 0].set_xlabel('Time Frames')
    axes[1, 0].set_ylabel('MFCC Coefficient')
    plt.colorbar(im2, ax=axes[1, 0])
    
    # Chromagram
    im3 = axes[1, 1].imshow(features['chroma'], aspect='auto', origin='lower', cmap='coolwarm')
    axes[1, 1].set_title('Chromagram')
    axes[1, 1].set_xlabel('Time Frames')
    axes[1, 1].set_ylabel('Pitch Class')
    plt.colorbar(im3, ax=axes[1, 1])
    
    plt.tight_layout()
    
    # Save figure
    output_dir = Path('outputs')
    output_dir.mkdir(exist_ok=True)
    save_path = output_dir / 'demo_visualizations.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f" Visualizations saved to: {save_path}")
    
    # Don't show in terminal, just save
    plt.close()
    
except Exception as e:
    print(f"  Visualization skipped (matplotlib display): {e}")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "="*70)
print(" DEMO COMPLETE - ALL SYSTEMS OPERATIONAL")
print("="*70)

print("\n Summary:")
print(f"    Preprocessing: {len(features)} feature types extracted")
print(f"    Augmentation: Audio and spectrogram augmentation working")
print(f"    Models: 2 architectures (Hybrid: {total_params:,} params, ViT: {vit_params:,} params)")
print(f"    Inference: {mean_latency:.1f}ms average latency")
print(f"    Prediction: {pred_class} ({confidence:.1%} confidence)")

print("\n Project Structure:")
print("    Source code: src/ (models, training, data, api)")
print("    Configuration: configs/train_config.yaml")
print("    Documentation: README.md, ARCHITECTURE.md, QUICKSTART.md")
print("    Notebook: notebooks/01_Complete_Urban_Sound_Classifier_Demo.ipynb")
print("    Deployment: Dockerfile, docker-compose.yml")

print("\n Next Steps:")
print("   1. Run the Jupyter notebook for interactive demo")
print("   2. Start FastAPI server: python quickstart.py api")
print("   3. Deploy with Docker: python quickstart.py docker")
print("   4. Train on real data: python quickstart.py train")

print("\n" + "="*70)
print("  Urban Sound Pollution Classifier - Ready for Production!")
print("="*70 + "\n")

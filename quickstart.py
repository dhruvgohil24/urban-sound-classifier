#!/usr/bin/env python3
"""
Quick Start Script for Urban Sound Classifier

This script helps you get started quickly with:
- Data preparation
- Model training
- Evaluation
- Deployment
"""

import os
import sys
from pathlib import Path
import argparse


def setup_directories():
    """Create necessary directories."""
    dirs = [
        'data/raw',
        'data/processed/train',
        'data/processed/val',
        'data/processed/test',
        'models/checkpoints',
        'outputs',
        'logs'
    ]
    
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
    
    print(" Directories created successfully!")


def download_sample_data():
    """Download sample urban sound data."""
    print("📥 Downloading sample data...")
    print("   Please download UrbanSound8K dataset from:")
    print("   https://urbansounddataset.weebly.com/urbansound8k.html")
    print("   And extract to: data/raw/")


def train_model():
    """Train the model."""
    print("\n🏋  Starting model training...")
    os.system("python src/training/train.py --config configs/train_config.yaml")


def evaluate_model():
    """Evaluate trained model."""
    print("\n Evaluating model...")
    os.system("python scripts/evaluate.py --model models/best_model.pth")


def start_api():
    """Start FastAPI server."""
    print("\n Starting API server...")
    os.system("uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload")


def start_docker():
    """Start Docker containers."""
    print("\n🐳 Starting Docker containers...")
    os.system("docker-compose up -d")
    print("   API: http://localhost:8000")
    print("   Docs: http://localhost:8000/docs")
    print("   Prometheus: http://localhost:9090")
    print("   Grafana: http://localhost:3000")


def main():
    parser = argparse.ArgumentParser(description="Urban Sound Classifier Quick Start")
    parser.add_argument(
        'action',
        choices=['setup', 'download', 'train', 'eval', 'api', 'docker'],
        help='Action to perform'
    )
    
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("  URBAN SOUND POLLUTION CLASSIFIER")
    print("="*60 + "\n")
    
    if args.action == 'setup':
        setup_directories()
    elif args.action == 'download':
        download_sample_data()
    elif args.action == 'train':
        train_model()
    elif args.action == 'eval':
        evaluate_model()
    elif args.action == 'api':
        start_api()
    elif args.action == 'docker':
        start_docker()
    
    print("\n" + "="*60)
    print(" Done!")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()

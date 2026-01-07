#!/usr/bin/env python3
"""
Quick start script for the FastAPI server
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

if __name__ == "__main__":
    import uvicorn
    
    print("\n" + "="*70)
    print(" Starting Urban Sound Classifier API Server")
    print("="*70)
    print("\n Server will be available at:")
    print("   - API Docs (Swagger UI): http://localhost:8000/docs")
    print("   - Alternative Docs (ReDoc): http://localhost:8000/redoc")
    print("   - Health Check: http://localhost:8000/health")
    print("   - Prediction Endpoint: POST http://localhost:8000/predict")
    print("\n  Note: The model will be initialized on first request")
    print("   (may take a few seconds for first prediction)\n")
    print("="*70 + "\n")
    
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )

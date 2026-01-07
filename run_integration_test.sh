#!/bin/bash

# Simple integration test script

echo "=================================="
echo "🚀 Urban Sound Classifier - Integration Test"
echo "=================================="
echo ""

# Start the API server in the background
echo "Starting API server..."
cd /Users/dhruvgohil/Desktop/Coding/urban_sound_classifier
/Users/dhruvgohil/Desktop/Coding/ml-env/bin/python start_api.py > api_server.log 2>&1 &
SERVER_PID=$!

# Give the server time to start
echo "Waiting for server to start (10 seconds)..."
sleep 10

# Test health endpoint
echo ""
echo "Testing health endpoint..."
curl -s http://localhost:8000/health | python3 -m json.tool

# Run the full test suite
echo ""
echo "Running full API test suite..."
/Users/dhruvgohil/Desktop/Coding/ml-env/bin/python test_api.py

# Cleanup
echo ""
echo "Stopping server..."
kill $SERVER_PID 2>/dev/null || true

echo ""
echo "=================================="
echo "✅ Integration test complete!"
echo "=================================="

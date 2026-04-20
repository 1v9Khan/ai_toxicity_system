#!/bin/bash

# Real-time Voice Sentiment Analysis Setup Script

echo "Setting up Real-time Voice Sentiment Analysis System..."

# Create directory structure
echo "Creating directory structure..."
mkdir -p models
mkdir -p data
mkdir -p logs

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install PyTorch with CUDA support
echo "Installing PyTorch with CUDA support..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install requirements
echo "Installing requirements..."
pip install -r requirements.txt

# Download Whisper model
echo "Downloading Whisper model..."
python -c "from faster_whisper import WhisperModel; WhisperModel('small.en', device='cpu')"

# Train classifier (or download pre-trained)
echo "Setting up classifier..."
python train_classifier.py --epochs 3

echo "Setup complete!"
echo ""
echo "To start the system, run:"
echo "  source venv/bin/activate"
echo "  python main.py"

# Windows 11 Setup Script for Real-time Voice Sentiment Analysis
# Run this in PowerShell as Administrator for best results

Write-Host "Setting up Real-time Voice Sentiment Analysis for Windows 11..." -ForegroundColor Green

# Check if Python is installed
try {
    $pythonVersion = python --version 2>&1
    Write-Host "Found Python: $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "Python not found! Please install Python 3.11 from python.org" -ForegroundColor Red
    exit 1
}

# Create virtual environment
Write-Host "Creating virtual environment..." -ForegroundColor Yellow
python -m venv .venv

# Activate virtual environment
Write-Host "Activating virtual environment..." -ForegroundColor Yellow
& .\.venv\Scripts\Activate.ps1

# Upgrade pip
Write-Host "Upgrading pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip

# Install PyTorch with CUDA 12.1 (best for RTX 4070 Ti)
Write-Host "Installing PyTorch with CUDA 12.1 support..." -ForegroundColor Yellow
pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision torchaudio

# Install core dependencies
Write-Host "Installing core dependencies..." -ForegroundColor Yellow
pip install -r requirements.txt

# Install additional Windows-specific packages
Write-Host "Installing Windows-specific packages..." -ForegroundColor Yellow
pip install onnxruntime-gpu

# Create directory structure
Write-Host "Creating directory structure..." -ForegroundColor Yellow
New-Item -ItemType Directory -Force -Path "models"
New-Item -ItemType Directory -Force -Path "data"
New-Item -ItemType Directory -Force -Path "logs"

# Download Whisper model
Write-Host "Downloading Whisper model..." -ForegroundColor Yellow
python -c "from faster_whisper import WhisperModel; WhisperModel('small.en', device='cpu')"

# Train classifier
Write-Host "Training classifier..." -ForegroundColor Yellow
python train_classifier.py --epochs 3

Write-Host "Setup complete!" -ForegroundColor Green
Write-Host ""
Write-Host "To start the system:" -ForegroundColor Cyan
Write-Host "  .\.venv\Scripts\Activate.ps1" -ForegroundColor White
Write-Host "  python main.py --list-devices  # List audio devices" -ForegroundColor White
Write-Host "  python main.py --model small.en --device <INDEX>" -ForegroundColor White
Write-Host ""
Write-Host "Windows Audio Tips:" -ForegroundColor Cyan
Write-Host "  - Enable microphone access in Windows Settings" -ForegroundColor White
Write-Host "  - Disable audio enhancements for your microphone" -ForegroundColor White
Write-Host "  - Set microphone format to 16 kHz, 16-bit" -ForegroundColor White
Write-Host "  - Enable exclusive mode for lowest latency" -ForegroundColor White

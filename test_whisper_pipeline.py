#!/usr/bin/env python3
"""
Test script for Whisper training pipeline
Verifies that all components work correctly
"""

import os
import sys
import json
import logging
from pathlib import Path
import numpy as np
import soundfile as sf

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_test_audio_data():
    """Create test audio files for pipeline testing"""
    logger.info("Creating test audio data...")
    
    # Create training_audio directory
    audio_dir = Path("data/training_audio")
    audio_dir.mkdir(parents=True, exist_ok=True)
    
    # Test audio samples (sine waves with different frequencies)
    sample_rate = 16000
    duration = 2.0  # seconds
    
    test_samples = [
        ("test_001.wav", 440, "fuck off"),  # A4 note
        ("test_002.wav", 523, "bro"),       # C5 note
        ("test_003.wav", 659, "yo"),        # E5 note
        ("test_004.wav", 880, "what"),      # A5 note
        ("test_005.wav", 1047, "fuck"),     # C6 note
    ]
    
    for filename, frequency, text in test_samples:
        # Generate sine wave
        t = np.linspace(0, duration, int(sample_rate * duration), False)
        audio = np.sin(2 * np.pi * frequency * t) * 0.3
        
        # Add some noise to make it more realistic
        noise = np.random.normal(0, 0.05, len(audio))
        audio = audio + noise
        
        # Save audio file
        audio_path = audio_dir / filename
        sf.write(audio_path, audio, sample_rate)
        logger.info(f"Created {audio_path}")
    
    return [filename for filename, _, _ in test_samples]

def create_test_training_data(audio_files):
    """Create test training data JSON"""
    logger.info("Creating test training data...")
    
    test_data = []
    
    # Create some correct samples
    for i in range(3):
        test_data.append({
            "timestamp": f"2025-01-17T12:30:{i:02d}.123456",
            "transcript": f"correct transcript {i}",
            "correct": True,
            "correction": None,
            "audio_file": None
        })
    
    # Create some incorrect samples with corrections
    corrections = ["fuck off", "bro", "yo", "what", "fuck"]
    for i, (audio_file, correction) in enumerate(zip(audio_files, corrections)):
        test_data.append({
            "timestamp": f"2025-01-17T12:31:{i:02d}.123456",
            "transcript": f"incorrect transcript {i}",
            "correct": False,
            "correction": correction,
            "audio_file": audio_file
        })
    
    # Save test data
    data_file = Path("data/whisper_training_data.json")
    with open(data_file, 'w', encoding='utf-8') as f:
        json.dump(test_data, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Created {data_file} with {len(test_data)} samples")
    return data_file

def test_data_preparation():
    """Test the data preparation script"""
    logger.info("Testing data preparation...")
    
    try:
        from scripts.prepare_whisper_data import WhisperDataPreparator
        
        preparator = WhisperDataPreparator("data", "data/whisper_training")
        dataset = preparator.prepare_dataset(0.8)
        preparator.save_dataset(dataset)
        
        logger.info("âœ… Data preparation test passed")
        return True
        
    except Exception as e:
        logger.error(f"âŒ Data preparation test failed: {e}")
        return False

def test_dataset_creation():
    """Test the dataset creation script"""
    logger.info("Testing dataset creation...")
    
    try:
        from scripts.create_whisper_dataset import WhisperDatasetCreator
        
        creator = WhisperDatasetCreator("openai/whisper-tiny")  # Use tiny model for testing
        dataset = creator.create_dataset("data/whisper_training", "data/whisper_hf_dataset", batch_size=2)
        
        logger.info("âœ… Dataset creation test passed")
        return True
        
    except Exception as e:
        logger.error(f"âŒ Dataset creation test failed: {e}")
        return False

def test_imports():
    """Test that all required packages can be imported"""
    logger.info("Testing package imports...")
    
    required_packages = [
        "torch",
        "transformers", 
        "datasets",
        "evaluate",
        "librosa",
        "soundfile",
        "pandas",
        "numpy",
        "sklearn",
        "tqdm"
    ]
    
    failed_imports = []
    
    for package in required_packages:
        try:
            __import__(package)
            logger.info(f"âœ… {package}")
        except ImportError as e:
            logger.error(f"âŒ {package}: {e}")
            failed_imports.append(package)
    
    if failed_imports:
        logger.error(f"Failed to import: {failed_imports}")
        logger.error("Please install missing packages with: pip install -r requirements_whisper.txt")
        return False
    
    logger.info("âœ… All package imports successful")
    return True

def main():
    """Run all tests"""
    logger.info("ðŸ§ª Starting Whisper pipeline tests...")
    
    # Test 1: Package imports
    if not test_imports():
        logger.error("âŒ Import test failed. Please install dependencies first.")
        return False
    
    # Test 2: Create test data
    try:
        audio_files = create_test_audio_data()
        create_test_training_data(audio_files)
        logger.info("âœ… Test data creation successful")
    except Exception as e:
        logger.error(f"âŒ Test data creation failed: {e}")
        return False
    
    # Test 3: Data preparation
    if not test_data_preparation():
        logger.error("âŒ Data preparation test failed")
        return False
    
    # Test 4: Dataset creation
    if not test_dataset_creation():
        logger.error("âŒ Dataset creation test failed")
        return False
    
    logger.info("ðŸŽ‰ All tests passed! Pipeline is ready to use.")
    logger.info("ðŸ“ Test data created in data/ directory")
    logger.info("ðŸš€ You can now run: python train_whisper_pipeline.py --max-steps 100 --batch-size 1")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

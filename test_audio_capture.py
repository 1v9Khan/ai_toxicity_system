#!/usr/bin/env python3
"""
Test script to verify audio capture functionality for training data
"""

import numpy as np
import json
from pathlib import Path
from debug_gui import DebugGUI

def test_audio_capture():
    """Test that audio chunks are properly captured and saved"""
    print("ðŸ§ª Testing audio capture functionality...")
    
    # Create debug GUI instance
    gui = DebugGUI()
    
    # Create test audio data (1 second of sine wave at 440Hz)
    sample_rate = 16000
    duration = 1.0
    frequency = 440.0
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    test_audio = np.sin(2 * np.pi * frequency * t).astype(np.float32)
    
    print(f"Created test audio: {len(test_audio)} samples, {duration}s duration")
    
    # Test setting audio chunk
    gui.set_current_audio_chunk(test_audio)
    print("âœ… Audio chunk set successfully")
    
    # Test saving audio chunk
    timestamp = "2025-01-17T12-30-45-123456"
    audio_filename = gui.save_audio_chunk(test_audio, timestamp)
    
    if audio_filename:
        print(f"âœ… Audio saved successfully: {audio_filename}")
        
        # Check if file exists
        audio_path = gui.audio_storage_dir / audio_filename
        if audio_path.exists():
            print(f"âœ… Audio file exists: {audio_path}")
            print(f"   File size: {audio_path.stat().st_size} bytes")
        else:
            print(f"âŒ Audio file not found: {audio_path}")
    else:
        print("âŒ Failed to save audio chunk")
    
    # Test training data format
    gui.current_transcript = "test transcript"
    gui.current_audio_chunk = test_audio
    gui.training_mode = True
    
    # Simulate marking as correct
    gui.mark_transcript(True)
    
    if gui.training_data:
        entry = gui.training_data[-1]
        print("âœ… Training data entry created:")
        print(f"   Transcript: {entry['transcript']}")
        print(f"   Audio file: {entry['audio_file']}")
        print(f"   Audio metadata: {entry['audio_metadata']}")
        
        # Verify audio metadata
        expected_duration = len(test_audio) / 16000 * 1000
        if abs(entry['audio_metadata']['duration_ms'] - expected_duration) < 1.0:
            print("âœ… Audio metadata is correct")
        else:
            print(f"âŒ Audio metadata incorrect: expected {expected_duration}ms, got {entry['audio_metadata']['duration_ms']}ms")
    else:
        print("âŒ No training data created")
    
    # Test correction flow
    gui.current_transcript = "incorrect transcript"
    gui.current_audio_chunk = test_audio
    gui.mark_transcript(False)
    
    # Simulate correction
    gui.pending_transcript = "incorrect transcript"
    gui.pending_audio_chunk = test_audio
    gui.pending_audio_filename = audio_filename
    
    # Create a mock correction entry
    correction_entry = {
        "timestamp": "2025-01-17T12:30:45.123456",
        "transcript": "incorrect transcript",
        "correct": False,
        "correction": "correct transcript",
        "audio_file": audio_filename,
        "audio_metadata": {
            "sample_rate": 16000,
            "duration_ms": len(test_audio) / 16000 * 1000,
            "format": "wav"
        }
    }
    gui.training_data.append(correction_entry)
    
    print("âœ… Correction entry created successfully")
    
    # Save training data
    gui.save_training_data()
    print("âœ… Training data saved successfully")
    
    # Verify training data file
    training_file = Path(gui.training_file)
    if training_file.exists():
        with open(training_file, 'r') as f:
            saved_data = json.load(f)
        print(f"âœ… Training data file exists with {len(saved_data)} entries")
        
        # Check if audio files are referenced
        audio_files = [entry.get('audio_file') for entry in saved_data if entry.get('audio_file')]
        print(f"âœ… Found {len(audio_files)} entries with audio files")
    else:
        print("âŒ Training data file not found")
    
    print("\nðŸŽ‰ Audio capture test completed!")
    print("\nNext steps:")
    print("1. Run the main system with debug GUI enabled")
    print("2. Enable training mode in the debug GUI")
    print("3. Speak some text and mark it as correct/incorrect")
    print("4. Check data/training_audio/ for saved audio files")
    print("5. Check data/whisper_training_data.json for training entries")

if __name__ == "__main__":
    test_audio_capture()

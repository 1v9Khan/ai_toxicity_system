#!/usr/bin/env python3
"""
Whisper optimizations for enhanced ASR processing
"""

import numpy as np
from typing import Dict, Any, Optional, Callable

def get_enhanced_whisper_params(config) -> Dict[str, Any]:
    """Get enhanced parameters for Whisper transcription"""
    return {
        "beam_size": getattr(config, 'beam_size', 5),
        "best_of": getattr(config, 'best_of', 5),
        "temperature": getattr(config, 'temperature', 0.0),
        "condition_on_previous_text": getattr(config, 'condition_on_previous_text', True),
        "initial_prompt": getattr(config, 'initial_prompt', None),
        "word_timestamps": True,
        "vad_filter": True,
        "vad_parameters": {"threshold": 0.5},
    }

def create_audio_preprocessing_pipeline(config) -> Optional[Callable]:
    """Create an audio preprocessing pipeline"""
    def preprocess_audio(audio_data: np.ndarray) -> np.ndarray:
        """Simple audio preprocessing - normalize and ensure float32"""
        if audio_data.dtype != np.float32:
            audio_data = audio_data.astype(np.float32)
        
        # Normalize to [-1, 1] range if needed
        if np.max(np.abs(audio_data)) > 1.0:
            audio_data = audio_data / np.max(np.abs(audio_data))
        
        return audio_data
    
    return preprocess_audio

#!/usr/bin/env python3
"""
Real-time Voice Sentiment Analysis for Gaming
Production-ready implementation with GPU acceleration
"""

import sys
import os
import time
import threading
import queue
import logging
import json
import argparse
import atexit
import weakref
import gc
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any
from dataclasses import dataclass, field
from enum import IntEnum
from contextlib import contextmanager

import numpy as np
import sounddevice as sd
import webrtcvad
from faster_whisper import WhisperModel
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import scipy.signal
import re
from collections import deque
import tkinter as tk
from tkinter import ttk
import signal
import subprocess
from flask import Flask, jsonify
from debug_gui import get_debug_gui, start_debug_gui

# Windows DPI awareness (add at top-level startup)
try:
    import ctypes
    ctypes.windll.shcore.SetProcessDpiAwareness(2)  # Per-monitor v2
except Exception:
    pass

class CleanupManager:
    """Comprehensive cleanup manager for all resources"""
    
    def __init__(self):
        self.resources = []
        self.cleanup_callbacks = []
        self.cleanup_lock = threading.Lock()
        self.cleanup_done = False
        self._register_atexit()
    
    def _register_atexit(self):
        """Register emergency cleanup with atexit"""
        atexit.register(self.emergency_cleanup)
    
    def add_resource(self, resource, cleanup_func=None):
        """Add a resource to be cleaned up"""
        with self.cleanup_lock:
            if self.cleanup_done:
                return
            
            if cleanup_func:
                self.resources.append((resource, cleanup_func))
            else:
                # Try to find a cleanup method
                if hasattr(resource, 'cleanup'):
                    self.resources.append((resource, resource.cleanup))
                elif hasattr(resource, 'close'):
                    self.resources.append((resource, resource.close))
                elif hasattr(resource, 'stop'):
                    self.resources.append((resource, resource.stop))
                elif hasattr(resource, 'destroy'):
                    self.resources.append((resource, resource.destroy))
    
    def add_callback(self, callback):
        """Add a custom cleanup callback"""
        with self.cleanup_lock:
            if self.cleanup_done:
                return
            self.cleanup_callbacks.append(callback)
    
    def cleanup(self):
        """Perform comprehensive cleanup"""
        with self.cleanup_lock:
            if self.cleanup_done:
                return
            self.cleanup_done = True
        
        logger.info("Starting comprehensive cleanup...")
        
        # Run custom callbacks first
        for callback in reversed(self.cleanup_callbacks):
            try:
                callback()
            except Exception as e:
                logger.error(f"Error in cleanup callback: {e}")
        
        # Clean up resources in reverse order
        for resource, cleanup_func in reversed(self.resources):
            try:
                if resource is not None:
                    cleanup_func()
            except Exception as e:
                logger.error(f"Error cleaning up resource {type(resource).__name__}: {e}")
        
        # Clear references
        self.resources.clear()
        self.cleanup_callbacks.clear()
        
        # Force garbage collection
        gc.collect()
        
        # Clear CUDA cache if available
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except Exception as e:
            logger.debug(f"CUDA cleanup failed: {e}")
        
        logger.info("Cleanup completed")
    
    def emergency_cleanup(self):
        """Emergency cleanup for atexit"""
        if not self.cleanup_done:
            logger.warning("Emergency cleanup triggered")
            self.cleanup()

# Global cleanup manager
cleanup_manager = CleanupManager()

# Custom logging handler for debug GUI
class DebugGUIHandler(logging.Handler):
    def __init__(self, debug_gui=None):
        super().__init__()
        self.debug_gui = debug_gui
        
    def emit(self, record):
        if self.debug_gui:
            self.debug_gui.add_log(record.levelname, record.getMessage())

# Setup logging
def setup_logging(debug_mode=False):
    """Setup logging configuration"""
    # Set log level based on debug mode
    log_level = logging.DEBUG if debug_mode else logging.INFO
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Setup root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    
    # Remove existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # Create console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # Create file handler for important logs only
    if not debug_mode:
        file_handler = logging.FileHandler('sentiment_analysis.log')
        file_handler.setLevel(logging.WARNING)  # Only log warnings and errors to file
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    
    return root_logger

# Initialize logging
logger = setup_logging(debug_mode=False)

# Constants
SAMPLE_RATE = 16000
FRAME_DURATION_MS = 30
FRAME_SIZE = int(SAMPLE_RATE * FRAME_DURATION_MS / 1000)
PARTIAL_EMIT_MS = 180
BUFFER_SIZE = 10  # seconds of audio buffer

# Audio device helpers
def pick_hostapi(preferred=("Windows WASAPI", "Windows WDM-KS", "MME", "Windows DirectSound")):
    """Pick the best available host API for low latency"""
    apis = sd.query_hostapis()
    name_to_idx = {a["name"]: i for i, a in enumerate(apis)}
    for name in preferred:
        if name in name_to_idx:
            return name_to_idx[name]
    return None

def list_input_devices(hostapi_idx=None):
    """List available input devices"""
    devs = sd.query_devices()
    return [(i, d["name"], d["hostapi"]) for i, d in enumerate(devs) 
            if d["max_input_channels"] > 0 and (hostapi_idx is None or d["hostapi"] == hostapi_idx)]


class SentimentClass(IntEnum):
    POSITIVE = 0
    NEGATIVE = 1
    NEUTRAL = 2

@dataclass
class Config:
    """System configuration"""
    # Audio settings
    capture_sample_rate: int = 48000  # New: capture rate
    processing_sample_rate: int = 16000  # New: processing rate 
    sample_rate: int = 16000  # Keep for backwards compatibility
    frame_duration_ms: int = 30
    device_index: Optional[int] = None
    
    # ASR settings - Maximum Accuracy Configuration
    asr_model: str = "large-v3"  # Best accuracy model
    asr_device: str = "cuda"
    asr_compute_type: str = "float16"
    beam_size: int = 1
    best_of: int = 3  # Multiple sampling for robustness
    temperature: float = 0.2  # Better handling of unclear audio
    vad_min_speech_ms: int = 50  # Much more sensitive VAD
    
    # Classifier settings
    classifier_model_path: str = "models/toxicbert-ft-v11-balanced"
    classifier_device: str = "cuda"
    classifier_max_length: int = 64
    
    # Smoothing settings
    ema_alpha: float = 0.4
    hysteresis_up: float = 0.25
    hysteresis_down: float = 0.15
    smoothing_window_s: float = 0.8
    
    # VAD settings
    vad_aggressiveness: int = 2
    
    # UI settings
    show_hud: bool = True
    enable_sound_cues: bool = True
    log_transcripts: bool = True
    
    # Privacy settings
    redact_names: bool = True
    local_only: bool = True
    
    # Debug settings
    show_debug_gui: bool = False
    
    # Plink settings
    plink_enabled: bool = True
    plink_port: str = "COM7"
    plink_file: str = "/ext/subghz/C2.sub"
    plink_count: int = 1
    plink_device: int = 0
    plink_path: str = r"C:\Program Files\PuTTY\plink.exe"
    plink_negative_cooldown: float = 5.0  # Cooldown in seconds for negative sentiment signals
    
    # Confidence thresholds for classification
    confidence_threshold_positive: float = 0.7
    confidence_threshold_negative: float = 0.7
    
    # Audio preprocessing
    preprocessing_gain: float = 8.0  # Increased gain for better word detection
    enable_noise_reduction: bool = True
    enable_audio_normalization: bool = True
    noise_reduction_strength: float = 0.1
    
    # Dynamic chunk settings for balanced single word and sentence detection
    dynamic_chunk_min_seconds: float = 1.5  # Balanced minimum - allows single words but not too aggressive
    dynamic_chunk_max_seconds: float = 8.0
    dynamic_chunk_extension_seconds: float = 0.8  # Slightly longer extension for sentences
    dynamic_chunk_silence_threshold_seconds: float = 1.2  # Balanced silence threshold
    dynamic_chunk_speech_energy_threshold: float = 0.002  # Sensitive but not too aggressive

def validate_audio_config(config: Config) -> bool:
    """Validate audio configuration and provide helpful error messages"""
    logger.info("Validating audio configuration...")
    
    # Check if device index is specified
    if config.device_index is None:
        logger.warning("No device index specified in config, will use system default")
        return True
    
    # Check if device exists
    try:
        device_info = sd.query_devices(config.device_index)
        logger.info(f"Device {config.device_index}: {device_info['name']} ({sd.query_hostapis()[device_info['hostapi']]['name']})")
        
        # Check if device has input channels
        if device_info['max_input_channels'] == 0:
            logger.error(f"Device {config.device_index} ({device_info['name']}) has no input channels")
            return False
        
        # Check sample rate compatibility
        if device_info['default_samplerate'] != config.capture_sample_rate:
            logger.warning(f"Device default sample rate ({device_info['default_samplerate']}) differs from capture config ({config.capture_sample_rate})")
        
        logger.info("Audio configuration validation passed")
        return True
        
    except Exception as e:
        logger.error(f"Device {config.device_index} not found: {e}")
        return False

def suggest_voiceMeeter_devices():
    """Suggest VoiceMeeter device indices based on available devices"""
    devices = sd.query_devices()
    voiceMeeter_devices = []
    
    for i, device in enumerate(devices):
        if 'voicemeeter' in device['name'].lower() and device['max_input_channels'] > 0:
            hostapi_name = sd.query_hostapis()[device['hostapi']]['name']
            voiceMeeter_devices.append((i, device['name'], hostapi_name))
    
    if voiceMeeter_devices:
        logger.info("Found VoiceMeeter devices:")
        for idx, name, hostapi in voiceMeeter_devices:
            logger.info(f"  Device {idx}: {name} ({hostapi})")
    else:
        logger.warning("No VoiceMeeter devices found. Make sure VoiceMeeter is installed and running.")
    
    return voiceMeeter_devices

def test_audio_devices():
    """Test all available audio input devices and return working ones"""
    devices = sd.query_devices()
    working_devices = []
    sample_rates = [48000, 44100, 16000]
    
    logger.info("Testing audio devices...")
    
    for i, device in enumerate(devices):
        if device['max_input_channels'] > 0:
            device_name = device['name']
            hostapi_name = sd.query_hostapis()[device['hostapi']]['name']
            
            for sample_rate in sample_rates:
                try:
                    # Quick test with minimal configuration
                    with sd.InputStream(device=i, channels=1, samplerate=sample_rate, blocksize=1024):
                        working_devices.append((i, device_name, hostapi_name, sample_rate))
                        logger.info(f"âœ“ Device {i}: {device_name} ({hostapi_name}) @ {sample_rate}Hz")
                        break  # Found working sample rate for this device
                except Exception as e:
                    logger.debug(f"âœ— Device {i} @ {sample_rate}Hz failed: {e}")
                    continue
    
    if not working_devices:
        logger.warning("No working audio devices found!")
    else:
        logger.info(f"Found {len(working_devices)} working device configurations")
    
    return working_devices

class RingBuffer:
    """Thread-safe ring buffer for audio data"""
    
    def __init__(self, maxsize: int):
        self.maxsize = maxsize
        self.buffer = np.zeros(maxsize, dtype=np.float32)
        self.write_pos = 0
        self.read_pos = 0
        self.lock = threading.Lock()
    
    def write(self, data: np.ndarray) -> int:
        """Write data to buffer, return number of samples written"""
        with self.lock:
            n = len(data)
            if n > self.maxsize:
                data = data[-self.maxsize:]
                n = self.maxsize
            
            end_pos = self.write_pos + n
            if end_pos <= self.maxsize:
                self.buffer[self.write_pos:end_pos] = data
            else:
                first_part = self.maxsize - self.write_pos
                self.buffer[self.write_pos:] = data[:first_part]
                self.buffer[:n-first_part] = data[first_part:]
            
            self.write_pos = end_pos % self.maxsize
            return n
    
    def read(self, n: int) -> np.ndarray:
        """Read n samples from buffer"""
        with self.lock:
            available = (self.write_pos - self.read_pos) % self.maxsize
            if available == 0:
                return np.array([], dtype=np.float32)
            
            n = min(n, available)
            end_pos = self.read_pos + n
            
            if end_pos <= self.maxsize:
                data = self.buffer[self.read_pos:end_pos].copy()
            else:
                first_part = self.maxsize - self.read_pos
                data = np.concatenate([
                    self.buffer[self.read_pos:],
                    self.buffer[:n-first_part]
                ])
            
            self.read_pos = end_pos % self.maxsize
            return data
    
    def available(self) -> int:
        """Get number of available samples"""
        with self.lock:
            return (self.write_pos - self.read_pos) % self.maxsize

class AudioCapture:
    """High-priority audio capture thread with real-time resampling"""
    
    def __init__(self, config: Config, buffer: RingBuffer):
        logger.info("=== AudioCapture.__init__ START ===")
        logger.info(f"AudioCapture.__init__: config.capture_sample_rate = {config.capture_sample_rate}")
        logger.info(f"AudioCapture.__init__: config.processing_sample_rate = {config.processing_sample_rate}")
        logger.info(f"AudioCapture.__init__: config.device_index = {config.device_index}")
        logger.info(f"AudioCapture.__init__: buffer type = {type(buffer)}")
        
        self.config = config
        self.buffer = buffer
        self.running = False
        self.thread = None
        self.stream = None
        
        # Calculate resampling ratio
        self.downsample_ratio = config.capture_sample_rate // config.processing_sample_rate
        logger.info(f"AudioCapture.__init__: downsample_ratio = {self.downsample_ratio}")
        logger.info(f"Audio resampling: {config.capture_sample_rate}Hz -> {config.processing_sample_rate}Hz (ratio: {self.downsample_ratio})")
        
        logger.info("=== AudioCapture.__init__ END ===")
        
    def audio_callback(self, indata, frames, time_info, status):
        """Audio callback with real-time resampling"""
        # Removed verbose debug logging to prevent log flooding
        
        if status:
            logger.warning(f"Audio callback status: {status}")
        
        # Convert to mono if needed
        audio = indata[:, 0] if len(indata.shape) > 1 else indata
        
        # Downsample from capture rate to processing rate
        if self.config.capture_sample_rate != self.config.processing_sample_rate:
            # Simple decimation (every Nth sample for 48kHz -> 16kHz)
            audio_resampled = audio[::self.downsample_ratio]
        else:
            audio_resampled = audio
        
        # Calculate audio level for debug GUI (use resampled audio)
        raw_audio_level = np.sqrt(np.mean(audio_resampled**2))
        
        # Calculate processed audio level (after gain is applied)
        processed_audio = audio_resampled * self.config.preprocessing_gain
        processed_audio_level = np.sqrt(np.mean(processed_audio**2))
        
        # Check debug_gui availability and update if present
        if hasattr(self, 'debug_gui') and self.debug_gui is not None:
            try:
                self.debug_gui.add_audio_data(raw_audio_level, processed_audio_level)
            except Exception as e:
                logger.error(f"Audio callback: debug_gui.add_audio_data failed: {e}")
        
        # Write resampled audio to ring buffer (non-blocking)
        try:
            self.buffer.write(audio_resampled.flatten())
        except Exception as e:
            logger.error(f"Audio callback: buffer.write failed: {e}")
    
    def start(self):
        """Start audio capture with comprehensive device fallback"""
        logger.info("=== AudioCapture.start START ===")
        logger.info(f"AudioCapture.start: self.running = {self.running}")
        self.running = True
        logger.info(f"AudioCapture.start: self.running set to {self.running}")
        
        # Pick best host API for low latency
        logger.info("AudioCapture.start: calling pick_hostapi()")
        ha = pick_hostapi()
        logger.info(f"AudioCapture.start: pick_hostapi() returned {ha}")
        if ha is not None:
            hostapi_name = sd.query_hostapis()[ha]['name']
            logger.info(f"Preferred host API: {hostapi_name}")
        else:
            logger.warning("AudioCapture.start: no preferred host API found")
        
        # Comprehensive device fallback logic
        logger.info("AudioCapture.start: building device candidates list")
        device_candidates = []
        
        # Add system default first
        device_candidates.append(None)  # System default
        logger.info("AudioCapture.start: added system default to candidates")
        
        # Add configured device
        if self.config.device_index is not None:
            device_candidates.append(self.config.device_index)
            logger.info(f"AudioCapture.start: added configured device {self.config.device_index} to candidates")
        else:
            logger.info("AudioCapture.start: no configured device index")
        
        # Add common working devices
        fallback_devices = [54, 21, 6, 1, 2, 3]  # VoiceMeeter variants and common devices
        device_candidates.extend(fallback_devices)
        logger.info(f"AudioCapture.start: added fallback devices {fallback_devices} to candidates")
        logger.info(f"AudioCapture.start: total device candidates = {device_candidates}")
        
        # Try different sample rates
        sample_rates = [self.config.capture_sample_rate, 44100, 48000, 16000]
        logger.info(f"AudioCapture.start: sample rates to try = {sample_rates}")
        
        stream_started = False
        attempt_count = 0
        for device_idx in device_candidates:
            logger.info(f"AudioCapture.start: trying device {device_idx}")
            for sample_rate in sample_rates:
                attempt_count += 1
                logger.info(f"AudioCapture.start: attempt {attempt_count} - device {device_idx} @ {sample_rate}Hz")
                try:
                    # Test device availability first
                    if device_idx is not None:
                        logger.debug(f"AudioCapture.start: querying device {device_idx}")
                        device_info = sd.query_devices(device_idx)
                        logger.debug(f"AudioCapture.start: device {device_idx} info = {device_info}")
                        if device_info['max_input_channels'] == 0:
                            logger.debug(f"Device {device_idx} ({device_info['name']}) has no input channels, skipping")
                            continue
                        logger.debug(f"AudioCapture.start: device {device_idx} has {device_info['max_input_channels']} input channels")
                    
                    # Stream configuration
                    blocksize = int(sample_rate * self.config.frame_duration_ms / 1000)
                    logger.debug(f"AudioCapture.start: calculated blocksize = {blocksize}")
                    
                    kwargs = dict(
                        callback=self.audio_callback,
                        channels=1,
                        samplerate=sample_rate,
                        blocksize=blocksize,
                        device=device_idx,
                        dtype=np.float32
                    )
                    logger.debug(f"AudioCapture.start: stream kwargs = {kwargs}")
                    
                    device_name = "System Default" if device_idx is None else f"Device {device_idx}"
                    logger.info(f"Attempting: {device_name} @ {sample_rate}Hz")
                    
                    # Test stream creation
                    logger.info("AudioCapture.start: creating InputStream")
                    self.stream = sd.InputStream(**kwargs)
                    logger.info("AudioCapture.start: InputStream created successfully")
                    
                    logger.info("AudioCapture.start: starting stream")
                    self.stream.start()
                    logger.info("AudioCapture.start: stream started successfully")
                    
                    # Update sample rate config if different
                    if sample_rate != self.config.capture_sample_rate:
                        old_rate = self.config.capture_sample_rate
                        self.config.capture_sample_rate = sample_rate
                        logger.info(f"Updated capture sample rate: {old_rate}Hz -> {sample_rate}Hz")
                        # Recalculate downsample ratio
                        self.downsample_ratio = self.config.capture_sample_rate // self.config.processing_sample_rate
                        logger.info(f"AudioCapture.start: recalculated downsample_ratio = {self.downsample_ratio}")
                    
                    logger.info(f"âœ“ Audio started successfully: {device_name} @ {sample_rate}Hz")
                    stream_started = True
                    logger.info(f"AudioCapture.start: stream_started = {stream_started}")
                    break
                    
                except Exception as e:
                    logger.debug(f"Failed {device_name} @ {sample_rate}Hz: {e}")
                    if self.stream:
                        try:
                            logger.debug("AudioCapture.start: closing failed stream")
                            self.stream.close()
                            logger.debug("AudioCapture.start: stream closed successfully")
                        except Exception as close_e:
                            logger.debug(f"AudioCapture.start: error closing stream: {close_e}")
                        self.stream = None
                    continue
            
            if stream_started:
                logger.info(f"AudioCapture.start: stream started successfully, breaking device loop")
                break
        
        logger.info(f"AudioCapture.start: final stream_started = {stream_started}")
        if not stream_started:
            logger.error("Failed to start audio with any device/sample rate combination")
            # Update GUI to show the actual failure
            has_debug_gui = hasattr(self, 'debug_gui')
            debug_gui_exists = has_debug_gui and self.debug_gui is not None
            logger.info(f"AudioCapture.start: has_debug_gui = {has_debug_gui}")
            logger.info(f"AudioCapture.start: debug_gui_exists = {debug_gui_exists}")
            
            if debug_gui_exists:
                logger.info("AudioCapture.start: updating debug GUI to Failed status")
                try:
                    self.debug_gui.update_status("Audio Capture", "Failed", "#F44336")
                    logger.info("AudioCapture.start: debug GUI updated to Failed")
                except Exception as e:
                    logger.error(f"AudioCapture.start: failed to update debug GUI: {e}")
            else:
                logger.info("AudioCapture.start: no debug GUI available for status update")
            
            raise RuntimeError("Failed to start audio capture with any available device. Please check your audio configuration.")
        
        # Only update to "Running" if we actually succeeded
        has_debug_gui = hasattr(self, 'debug_gui')
        debug_gui_exists = has_debug_gui and self.debug_gui is not None
        logger.info(f"AudioCapture.start: has_debug_gui = {has_debug_gui}")
        logger.info(f"AudioCapture.start: debug_gui_exists = {debug_gui_exists}")
        
        if debug_gui_exists:
            logger.info("AudioCapture.start: updating debug GUI to Running status")
            try:
                self.debug_gui.update_status("Audio Capture", "Running", "#4CAF50")
                logger.info("AudioCapture.start: debug GUI updated to Running")
                logger.info("Updated debug GUI: Audio Capture -> Running")
            except Exception as e:
                logger.error(f"AudioCapture.start: failed to update debug GUI to Running: {e}")
        else:
            logger.info("AudioCapture.start: no debug GUI available for Running status update")
        
        logger.info("=== AudioCapture.start END ===")
        return True
    
    def stop(self):
        """Stop audio capture"""
        self.running = False
        if self.stream:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception as e:
                logger.error(f"Error stopping audio stream: {e}")
            finally:
                self.stream = None
        logger.info("Audio capture stopped")
    
    def cleanup(self):
        """Comprehensive cleanup for audio capture"""
        logger.info("Cleaning up audio capture...")
        self.stop()
        
        # Clear buffer
        if hasattr(self, 'buffer') and self.buffer:
            try:
                with self.buffer.lock:
                    self.buffer.buffer.fill(0)
                    self.buffer.write_pos = 0
                    self.buffer.read_pos = 0
            except Exception as e:
                logger.error(f"Error clearing audio buffer: {e}")
        
        logger.info("Audio capture cleanup completed")

class VADProcessor:
    """WebRTC VAD processor"""
    
    def __init__(self, config: Config):
        self.config = config
        self.vad = webrtcvad.Vad(config.vad_aggressiveness)
        self.speech_buffer = []
        self.triggered = False
        self.num_voiced = 0
        self.num_unvoiced = 0
    
    def process_frame(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Process audio frame through VAD"""
        # Convert float32 to int16 for VAD
        frame_int16 = (frame * 32767).astype(np.int16)
        
        # Check if frame contains speech
        is_speech = self.vad.is_speech(
            frame_int16.tobytes(),
            self.config.sample_rate
        )
        
        if is_speech:
            self.num_voiced += 1
            if self.num_voiced > 2:
                self.triggered = True
                self.num_unvoiced = 0
        else:
            self.num_unvoiced += 1
            if self.num_unvoiced > 10 and self.triggered:
                # End of speech segment
                self.triggered = False
                self.num_voiced = 0
                if len(self.speech_buffer) > 0:
                    speech_data = np.concatenate(self.speech_buffer)
                    self.speech_buffer = []
                    return speech_data
        
        if self.triggered:
            self.speech_buffer.append(frame)
        
        return None

class ASRProcessor:
    """Faster-whisper ASR processor with GPU acceleration and streaming support"""
    
    def __init__(self, config: Config):
        self.config = config
        logger.info(f"Loading Whisper model {config.asr_model} on {config.asr_device}")
        
        # Set appropriate compute type based on device
        if config.asr_device == "cuda":
            compute_type = config.asr_compute_type  # Use float16 for GPU
        else:
            compute_type = "float32"  # Use float32 for CPU to avoid warnings
        
        self.model = WhisperModel(
            config.asr_model,
            device=config.asr_device,
            device_index=0 if config.asr_device == "cuda" else None,
            compute_type=compute_type
        )
        
        self.running = False
        self.chunk_queue = queue.Queue(maxsize=256)
    
    def preprocess_audio(self, audio: np.ndarray) -> np.ndarray:
        """Enhanced audio preprocessing for better Whisper accuracy, especially single words"""
        # Ensure float32
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        
        # Apply aggressive gain first to boost all audio levels
        if self.config.preprocessing_gain != 1.0:
            audio = audio * self.config.preprocessing_gain
        
        # Additional gain boost for very quiet audio before normalization
        max_val = np.max(np.abs(audio))
        if max_val > 0.0 and max_val < 0.05:  # Very quiet audio
            # Apply extra 2x gain for extremely quiet audio
            audio = audio * 2.0
        
        # Enhanced normalization for single words
        if self.config.enable_audio_normalization:
            max_val = np.max(np.abs(audio))
            if max_val > 0.0:  # Avoid division by zero
                # More aggressive normalization for quiet audio
                if max_val < 0.1:  # Very quiet audio (like single words)
                    audio = audio * (0.7 / max_val)  # Increased boost for quiet audio
                elif max_val > 0.95:  # Prevent clipping
                    audio = audio * (0.95 / max_val)
        
        # Simple noise reduction (high-pass filter)
        if self.config.enable_noise_reduction:
            # Remove DC offset
            audio = audio - np.mean(audio)
            
            # Simple high-pass filter to remove low-frequency noise
            # This helps with background hum and improves speech clarity
            if len(audio) > 1:
                # First-order high-pass filter (removes frequencies below ~80Hz)
                alpha = 0.95
                filtered = np.zeros_like(audio)
                filtered[0] = audio[0]
                for i in range(1, len(audio)):
                    filtered[i] = alpha * (filtered[i-1] + audio[i] - audio[i-1])
                audio = filtered
        
        # Ensure audio is in valid range
        audio = np.clip(audio, -1.0, 1.0)
        
        return audio
        
    def _chunk_iter(self, q: queue.Queue):
        """Generator that yields audio chunks from the queue"""
        while True:
            chunk = q.get()
            if chunk is None:  # Shutdown signal
                break
            # Ensure chunk is in the right format for Whisper
            if isinstance(chunk, np.ndarray):
                # Convert to float32 if needed
                if chunk.dtype != np.float32:
                    chunk = chunk.astype(np.float32)
                yield chunk
            else:
                yield chunk
    
    def start_stream(self, q: queue.Queue, on_text_callback):
        """Start streaming transcription with dynamic window extension based on speech detection"""
        def _run():
            try:
                # Dynamic chunk configuration from config
                MIN_CHUNK_SECONDS = getattr(self.config, 'dynamic_chunk_min_seconds', 2.0)
                MAX_CHUNK_SECONDS = getattr(self.config, 'dynamic_chunk_max_seconds', 10.0)
                EXTENSION_SECONDS = getattr(self.config, 'dynamic_chunk_extension_seconds', 1.0)
                SILENCE_THRESHOLD_SECONDS = getattr(self.config, 'dynamic_chunk_silence_threshold_seconds', 1.5)
                SPEECH_ENERGY_THRESHOLD = getattr(self.config, 'dynamic_chunk_speech_energy_threshold', 0.01)
                SAMPLE_RATE = 16000  # Processing sample rate
                
                MIN_CHUNK_SIZE = int(MIN_CHUNK_SECONDS * SAMPLE_RATE)
                MAX_CHUNK_SIZE = int(MAX_CHUNK_SECONDS * SAMPLE_RATE)
                EXTENSION_SIZE = int(EXTENSION_SECONDS * SAMPLE_RATE)
                SILENCE_THRESHOLD_SIZE = int(SILENCE_THRESHOLD_SECONDS * SAMPLE_RATE)
                
                current_chunk_buffer = []
                current_chunk_samples = 0
                chunk_counter = 0
                last_speech_position = 0
                silence_samples = 0
                
                logger.info(f"ASR: Starting dynamic chunk processing (min: {MIN_CHUNK_SECONDS}s, max: {MAX_CHUNK_SECONDS}s)...")
                
                while self.running:
                    try:
                        # Get audio chunk with timeout
                        chunk = q.get(timeout=0.1)  # Shorter timeout for more responsive processing
                        if chunk is None:  # Shutdown signal
                            break
                        
                        # Validate and format chunk
                        if isinstance(chunk, np.ndarray):
                            # Ensure proper format for Whisper
                            chunk = chunk.astype(np.float32)
                            
                            # Normalize if needed
                            if np.max(np.abs(chunk)) > 1.0:
                                chunk = chunk / np.max(np.abs(chunk))
                            
                            # Enhanced speech detection for single words
                            chunk_energy = np.mean(np.abs(chunk))
                            chunk_max = np.max(np.abs(chunk))
                            
                            # More sensitive speech detection - use lower thresholds for better single word detection
                            # Primary detection based on peak levels (more reliable for single words)
                            is_speech = (chunk_max > 0.02) or (chunk_energy > SPEECH_ENERGY_THRESHOLD * 0.5)
                            
                            # Debug logging for single word detection
                            if chunk_energy > 0.0001:  # Only log when there's some audio
                                logger.debug(f"ASR: Chunk energy: {chunk_energy:.6f}, max: {chunk_max:.6f}, speech: {is_speech}")
                            
                            # Add to current chunk buffer
                            current_chunk_buffer.append(chunk)
                            current_chunk_samples += len(chunk)
                            
                            # Update speech tracking
                            if is_speech:
                                last_speech_position = current_chunk_samples
                                silence_samples = 0
                                logger.debug(f"ASR: Speech detected at position {last_speech_position}")
                            else:
                                silence_samples += len(chunk)
                            
                            # Decision logic for when to process the chunk
                            should_process = False
                            process_reason = ""
                            
                            # Don't process immediately - let normal logic handle it
                            # This prevents cutting off sentences
                            
                            if current_chunk_samples >= MAX_CHUNK_SIZE:
                                # Maximum size reached - process regardless
                                should_process = True
                                process_reason = "max_size_reached"
                            elif current_chunk_samples >= MIN_CHUNK_SIZE:
                                # Check if we should extend or process
                                if silence_samples >= SILENCE_THRESHOLD_SIZE:
                                    # Enough silence detected - process the chunk
                                    should_process = True
                                    process_reason = "silence_detected"
                                    logger.info(f"ASR: Silence detected - processing chunk with {current_chunk_samples} samples")
                                elif current_chunk_samples - last_speech_position >= EXTENSION_SIZE:
                                    # We've extended enough beyond last speech - process
                                    should_process = True
                                    process_reason = "extension_complete"
                            
                            if should_process:
                                # Concatenate current chunk
                                current_chunk = np.concatenate(current_chunk_buffer)
                                
                                # Only transcribe if speech was actually detected in this chunk
                                if process_reason == "silence_detected" and last_speech_position == 0:
                                    # Pure silence chunk - no speech detected at all
                                    logger.info(f"ASR: Chunk #{chunk_counter + 1} - pure silence, skipping transcription")
                                    logger.info(f"ASR: Chunk #{chunk_counter + 1} transcription: ''")
                                    logger.info(f"ASR: Skipping analysis - no speech in current chunk")
                                    
                                    # Reset and continue without transcribing
                                    current_chunk_buffer = []
                                    current_chunk_samples = 0
                                    last_speech_position = 0
                                    silence_samples = 0
                                    continue
                                
                                # Only reach here if speech was detected OR max size reached
                                chunk_counter += 1
                                chunk_duration = len(current_chunk) / SAMPLE_RATE
                                
                                # Trim to last speech position + small buffer if we have silence
                                if process_reason == "silence_detected" and last_speech_position > 0:
                                    # Add small buffer after last speech
                                    buffer_samples = int(0.5 * SAMPLE_RATE)  # 0.5 second buffer
                                    trim_position = min(last_speech_position + buffer_samples, len(current_chunk))
                                    current_chunk = current_chunk[:trim_position]
                                
                                # TRANSCRIBE DYNAMIC CHUNK
                                logger.info(f"ASR: Transcribing chunk #{chunk_counter} ({chunk_duration:.1f}s, {len(current_chunk)} samples) - {process_reason}")
                                
                                try:
                                    # Apply enhanced audio preprocessing
                                    processed_audio = self.preprocess_audio(current_chunk)
                                    
                                    # Debug audio levels
                                    audio_rms = np.sqrt(np.mean(processed_audio**2))
                                    audio_max = np.max(np.abs(processed_audio))
                                    logger.info(f"ASR: Audio levels - RMS: {audio_rms:.4f}, Max: {audio_max:.4f}, Samples: {len(processed_audio)}")
                                    segments, _ = self.model.transcribe(
                                        audio=processed_audio,
                                        language="en",
                                        vad_filter=False,  # Disable VAD - use custom detection instead
                                        beam_size=self.config.beam_size,
                                        best_of=self.config.best_of,
                                        temperature=self.config.temperature,
                                        condition_on_previous_text=False,
                                        word_timestamps=False,
                                        without_timestamps=True
                                    )
                                    
                                    # Extract transcription from chunk
                                    chunk_transcription = ""
                                    for segment in segments:
                                        txt = (segment.text or "").strip()
                                        if txt and segment.no_speech_prob < 0.85:  # Balanced threshold
                                            chunk_transcription += txt + " "
                                    
                                    chunk_transcription = chunk_transcription.strip()
                                    logger.info(f"ASR: Chunk #{chunk_counter} transcription: '{chunk_transcription}'")
                                    
                                    # SENTIMENT ANALYSIS: Analyze each chunk independently
                                    if chunk_transcription.strip():
                                        logger.info(f"ASR: Analyzing dynamic chunk text: '{chunk_transcription}'")
                                        on_text_callback(chunk_transcription, final=True, audio_chunk=processed_audio)
                                    else:
                                        logger.info(f"ASR: Skipping analysis - no speech in current chunk")
                                    
                                except Exception as e:
                                    logger.error(f"ASR transcription error: {e}")
                                    logger.info(f"ASR: Skipping analysis - transcription error, no new content")
                                
                                # Reset current chunk buffer for next chunk
                                current_chunk_buffer = []
                                current_chunk_samples = 0
                                last_speech_position = 0
                                silence_samples = 0
                                
                    except queue.Empty:
                        # No audio data available - check if we should process current buffer
                        if current_chunk_samples >= MIN_CHUNK_SIZE and silence_samples >= SILENCE_THRESHOLD_SIZE:
                            # Process current buffer due to timeout and silence
                            current_chunk = np.concatenate(current_chunk_buffer)
                            chunk_counter += 1
                            chunk_duration = len(current_chunk) / SAMPLE_RATE
                            
                            logger.info(f"ASR: Processing chunk #{chunk_counter} ({chunk_duration:.1f}s) due to timeout")
                            
                            try:
                                # Apply preprocessing gain before transcribing
                                audio_with_gain = current_chunk * self.config.preprocessing_gain
                                segments, _ = self.model.transcribe(
                                    audio=audio_with_gain,
                                    language="en",
                                    vad_filter=False,  # Disable VAD - use custom detection instead
                                    beam_size=self.config.beam_size,
                                    best_of=self.config.best_of,
                                    temperature=self.config.temperature,
                                    condition_on_previous_text=False,
                                    word_timestamps=False,
                                    without_timestamps=True
                                )
                                
                                chunk_transcription = ""
                                for segment in segments:
                                    txt = (segment.text or "").strip()
                                    if txt and segment.no_speech_prob < 0.6:
                                        chunk_transcription += txt + " "
                                
                                chunk_transcription = chunk_transcription.strip()
                                logger.info(f"ASR: Timeout chunk transcription: '{chunk_transcription}'")
                                
                                if chunk_transcription.strip():
                                    on_text_callback(chunk_transcription, final=True, audio_chunk=processed_audio)
                                    
                            except Exception as e:
                                logger.error(f"ASR timeout transcription error: {e}")
                            
                            # Reset buffer
                            current_chunk_buffer = []
                            current_chunk_samples = 0
                            last_speech_position = 0
                            silence_samples = 0
                        
                        continue
                    except Exception as e:
                        logger.error(f"ASR chunk processing error: {e}")
                        
            except Exception as e:
                logger.error(f"ASR streaming error: {e}")
        
        self.running = True
        threading.Thread(target=_run, daemon=True).start()
        
        # Update debug GUI status
        if hasattr(self, 'debug_gui') and self.debug_gui:
            self.debug_gui.update_status("ASR Processing", "Running (5-second chunks)", "#4CAF50")
    
    def add_audio_chunk(self, audio_chunk: np.ndarray):
        """Add audio chunk to the processing queue"""
        if self.running:
            try:
                self.chunk_queue.put_nowait(audio_chunk)
            except queue.Full:
                # Drop oldest chunk if queue is full
                try:
                    self.chunk_queue.get_nowait()
                    self.chunk_queue.put_nowait(audio_chunk)
                except queue.Empty:
                    pass
    
    def stop(self):
        """Stop the streaming processor"""
        self.running = False
        try:
            self.chunk_queue.put_nowait(None)  # Signal shutdown
        except queue.Full:
            pass
    
    def cleanup(self):
        """Comprehensive cleanup for ASR processor"""
        logger.info("Cleaning up ASR processor...")
        self.stop()
        
        # Clear the queue
        try:
            while not self.chunk_queue.empty():
                try:
                    self.chunk_queue.get_nowait()
                except queue.Empty:
                    break
        except Exception as e:
            logger.error(f"Error clearing ASR queue: {e}")
        
        # Audio buffer is now local to the streaming thread, no cleanup needed
        
        # Unload the model
        if hasattr(self, 'model') and self.model:
            try:
                del self.model
                self.model = None
            except Exception as e:
                logger.error(f"Error unloading ASR model: {e}")
        
        logger.info("ASR processor cleanup completed")

class ToxicBERTClassifier:
    """Fine-tuned Toxic-BERT classifier with GPU acceleration"""
    
    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device(config.classifier_device)
        
        logger.info(f"Loading classifier from {config.classifier_model_path}")
        
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(config.classifier_model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            config.classifier_model_path,
            num_labels=2
        )
        
        # Move to GPU and set to eval mode
        self.model = self.model.to(self.device)
        if config.classifier_device == "cuda":
            self.model = self.model.half()  # FP16
        self.model.eval()
        
        # Warm up
        self._warmup()
        
        # Update debug GUI status
        if hasattr(self, 'debug_gui') and self.debug_gui:
            self.debug_gui.update_status("Model Status", "Loaded", "#4CAF50")
    
    def _warmup(self):
        """Warm up the model with dummy inference"""
        with torch.inference_mode():
            dummy_text = "warmup text"
            encoded = self.tokenizer(
                dummy_text,
                padding=True,
                truncation=True,
                max_length=self.config.classifier_max_length,
                return_tensors="pt"
            ).to(self.device)
            
            if self.config.classifier_device == "cuda":
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    _ = self.model(**encoded)
            else:
                _ = self.model(**encoded)
    
    @torch.inference_mode()
    def classify(self, texts: List[str]) -> np.ndarray:
        """Classify texts, return probability scores"""
        if not texts:
            return np.array([])
        
        # Tokenize
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.config.classifier_max_length,
            return_tensors="pt"
        ).to(self.device)
        
        # Forward pass
        if self.config.classifier_device == "cuda":
            with torch.cuda.amp.autocast(dtype=torch.float16):
                logits = self.model(**encoded).logits
        else:
            logits = self.model(**encoded).logits
        
        # Convert to probabilities
        probs = torch.softmax(logits, dim=-1)
        return probs.detach().cpu().numpy()
    
    def cleanup(self):
        """Comprehensive cleanup for classifier"""
        logger.info("Cleaning up classifier...")
        
        # Move model to CPU and clear GPU memory
        if hasattr(self, 'model') and self.model:
            try:
                # Move to CPU first to free GPU memory
                self.model = self.model.cpu()
                del self.model
                self.model = None
            except Exception as e:
                logger.error(f"Error unloading classifier model: {e}")
        
        # Clear tokenizer
        if hasattr(self, 'tokenizer') and self.tokenizer:
            try:
                del self.tokenizer
                self.tokenizer = None
            except Exception as e:
                logger.error(f"Error clearing tokenizer: {e}")
        
        # Clear CUDA cache
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except Exception as e:
            logger.debug(f"CUDA cache clear failed: {e}")
        
        logger.info("Classifier cleanup completed")

class RuleProcessor:
    """Rule-based sentiment adjustment"""
    
    def __init__(self):
        # Negative non-toxic patterns
        self.neg_nontox_patterns = [
            re.compile(r"^(what|why|how)\s+(are|is)\s+(you|u|my\s+team|you guys|guys)\b", re.I),
            re.compile(r"\b(ff|save (it|round)|we (lost|already lost)|give up)\b", re.I),
            re.compile(r"\b(your fault|throw(ing)?|feeding|inting)\b", re.I),
            re.compile(r"\b(why|what).*(doing|thinking)\b", re.I),
            re.compile(r"\b(stop|don't|quit)\s+(peek|push|rush)(ing)?\b", re.I),
            
            # Enhanced questioning/frustration patterns (NEW - for higher confidence)
            re.compile(r"\bwhat\s+are\s+you\s+guys\s+(doing|holding|thinking|playing)\b", re.I),
            re.compile(r"\bbro\s+what\s+are\s+you\s+guys\s+(doing|holding|thinking|playing)\b", re.I),
            re.compile(r"\bwhat'?s\s+wrong\s+with\s+(you\s+guys|you|this\s+team)\b", re.I),
            re.compile(r"\bcan\s+you\s+guys\s+not\s+(die|feed|throw|rush|peek)\b", re.I),
            re.compile(r"\bwhy\s+would\s+you\s+(guys\s+)?(do\s+that|flash\s+that|push\s+that|peek\s+that)\b", re.I),
            re.compile(r"\bwhat\s+are\s+you\s+guys\s+(holding|doing|thinking|playing|watching)\b", re.I),
        ]
        
        # Positive hint patterns
        self.pos_hint_patterns = [
            re.compile(r"\bnice\s+(shot|try|one|job)\b", re.I),
            re.compile(r"\bgood\s+(job|trade|round|try)\b", re.I),
            re.compile(r"\b(my bad|mb|sorry|sry|my fault)\b", re.I),
            re.compile(r"\b(i'?ll|let me)\s+(flash|smoke|entry)\b", re.I),
            re.compile(r"\brotat(e|ing)\b", re.I),
            re.compile(r"\b(nt|nice try|unlucky|close one)\b", re.I),
            re.compile(r"\b(gj|wp|gg|glhf)\b", re.I),
            
            # Confidence and encouragement patterns (NEW - addressing misclassification)
            re.compile(r"\bi\s+(can|will|'ll|'m gonna)\s+(carry|hard carry)\b", re.I),
            re.compile(r"\bi\s+got\s+(you|you guys|everyone|the team)\b", re.I),
            re.compile(r"\bi\s+(can|will|'ll|'m gonna)\s+kill\s+them\s+(all)?\b", re.I),
            re.compile(r"\bi\s+(can|will|'ll|'m gonna)\s+get\s+them\s+(all)?\b", re.I),
            re.compile(r"\bi\s+(can|will|'ll|'m gonna)\s+hold\s+this\b", re.I),
            re.compile(r"\bdon'?t\s+worry\s+i\s+(can|will|'ll|'m gonna|got)\b", re.I),
            re.compile(r"\btrust\s+me\s+i\s+(can|will|'ll|'m gonna|got)\b", re.I),
            re.compile(r"\bit'?s\s+okay\s+i\s+(can|will|'ll|'m gonna|got)\b", re.I),
            re.compile(r"\bi\s+(can|will|'ll|'m gonna)\s+carry\s+(this|this game|us|the team|you guys|everyone)\b", re.I),
            re.compile(r"\bi\s+(can|will|'ll|'m gonna)\s+hard\s+carry\s+(this|this game|us|the team|you guys|everyone)\b", re.I),
            
            # Tactical coordination and ability usage patterns (NEW - addressing false negatives)
            re.compile(r"\bcan\s+you\s+(dog|dart|molly|mute|drawn|scan|orb|heal|revive|flash|smoke|wall|tp|ult)\s+(this|that|here|there)\b", re.I),
            re.compile(r"\blet\s+me\s+(dog|dart|molly|mute|drawn|scan|orb|heal|revive|flash|smoke|wall|tp|ult)\s+(this|that|here|there)\b", re.I),
            re.compile(r"\byou\s+(dog|dart|molly|mute|drawn|scan|orb|heal|revive|flash|smoke|wall|tp|ult)\s+(this|that|here|there)\b", re.I),
            re.compile(r"\band\s+you\s+(dog|dart|molly|mute|drawn|scan|orb|heal|revive|flash|smoke|wall|tp|ult)\s+(this|that|here|there)\b", re.I),
            re.compile(r"\bcan\s+you\s+(dog|dart|molly|mute|drawn|scan|orb|heal|revive|flash|smoke|wall|tp|ult)\s+like\s+(this|that)\b", re.I),
            re.compile(r"\blet\s+me\s+(dog|dart|molly|mute|drawn|scan|orb|heal|revive|flash|smoke|wall|tp|ult)\s+like\s+(this|that)\b", re.I),
            re.compile(r"\byou\s+(dog|dart|molly|mute|drawn|scan|orb|heal|revive|flash|smoke|wall|tp|ult)\s+like\s+(this|that)\b", re.I),
            re.compile(r"\band\s+you\s+(dog|dart|molly|mute|drawn|scan|orb|heal|revive|flash|smoke|wall|tp|ult)\s+like\s+(this|that)\b", re.I),
            re.compile(r"\bcan\s+you\s+(jett|sage|phoenix|sova|viper|cypher|reyna|killjoy|breach|omen|brimstone|raze|skye|yoru|astra|kay/o|chamber|neon|fade|harbor|gekko|deadlock|iso|clove|vyse|tejo|waylay)\s+(this|that|here|there)\b", re.I),
            re.compile(r"\blet\s+me\s+(jett|sage|phoenix|sova|viper|cypher|reyna|killjoy|breach|omen|brimstone|raze|skye|yoru|astra|kay/o|chamber|neon|fade|harbor|gekko|deadlock|iso|clove|vyse|tejo|waylay)\s+(this|that|here|there)\b", re.I),
            re.compile(r"\byou\s+(jett|sage|phoenix|sova|viper|cypher|reyna|killjoy|breach|omen|brimstone|raze|skye|yoru|astra|kay/o|chamber|neon|fade|harbor|gekko|deadlock|iso|clove|vyse|tejo|waylay)\s+(this|that|here|there)\b", re.I),
            re.compile(r"\band\s+you\s+(jett|sage|phoenix|sova|viper|cypher|reyna|killjoy|breach|omen|brimstone|raze|skye|yoru|astra|kay/o|chamber|neon|fade|harbor|gekko|deadlock|iso|clove|vyse|tejo|waylay)\s+(this|that|here|there)\b", re.I),
        ]
        
        # Toxic patterns (backup for classifier)
        self.toxic_patterns = [
            re.compile(r"\b(trash|garbage|dogshit|braindead|retard)\b", re.I),
            re.compile(r"\buninstall\b", re.I),
            re.compile(r"\b(kys|kill yourself|hang yourself)\b", re.I),
        ]
    
    def apply_rules(self, text: str, classifier_scores: np.ndarray) -> Tuple[int, np.ndarray]:
        """Apply rule-based adjustments to classifier scores"""
        text_lower = text.lower().strip()
        scores = classifier_scores.copy()
        
        # Initialize boost array
        boost = np.zeros(2)
        
        # Check for negative patterns (including toxic)
        for pattern in self.toxic_patterns + self.neg_nontox_patterns:
            if pattern.search(text_lower):
                # Enhanced boost for specific questioning/frustration patterns
                if any(enhanced_pattern.search(text_lower) for enhanced_pattern in self.neg_nontox_patterns[5:]):
                    boost[SentimentClass.NEGATIVE] += 0.4  # Higher boost for enhanced patterns
                else:
                    boost[SentimentClass.NEGATIVE] += 0.2  # Standard boost
        
        # Check positive patterns
        for pattern in self.pos_hint_patterns:
            if pattern.search(text_lower):
                # Enhanced boost for tactical coordination patterns
                if any(tactical_pattern.search(text_lower) for tactical_pattern in self.pos_hint_patterns[10:]):
                    boost[SentimentClass.POSITIVE] += 0.4  # Higher boost for tactical patterns
                else:
                    boost[SentimentClass.POSITIVE] += 0.2  # Standard boost
        
        # Apply boosts and clip to valid range
        scores = np.clip(scores + boost, 0, 1)
        
        # Return the class with highest score after boosts
        return np.argmax(scores), scores

class SmoothingFilter:
    """EMA smoothing with hysteresis"""
    
    def __init__(self, config: Config):
        self.config = config
        self.ema = np.array([0.5, 0.5])  # Start neutral between positive/negative
        self.current_class = SentimentClass.POSITIVE  # Default to positive
        self.history = deque(maxlen=int(config.smoothing_window_s * 1000 / PARTIAL_EMIT_MS))
    
    def update(self, scores: np.ndarray) -> Tuple[int, float]:
        """Update EMA and apply hysteresis"""
        # Update EMA
        self.ema = self.config.ema_alpha * scores + (1 - self.config.ema_alpha) * self.ema
        
        # Normalize
        self.ema = self.ema / self.ema.sum()
        
        # Add to history
        self.history.append(self.ema.copy())
        
        # Get top class and confidence
        top_idx = int(np.argmax(self.ema))
        top_score = float(self.ema[top_idx])
        
        # Apply hysteresis - switch between positive and negative
        if top_idx != self.current_class and top_score >= self.config.hysteresis_up:
            # Switch to new dominant class
            self.current_class = top_idx
        elif top_score < self.config.hysteresis_down:
            # If confidence is low, keep current class but reduce confidence
            top_score = 0.5
        
        return self.current_class, top_score

class TextNormalizer:
    """Text normalization for gaming context"""
    
    def __init__(self):
        # Common gaming slang mappings
        self.slang_map = {
            "ur": "your",
            "u": "you",
            "r": "are",
            "n": "and",
            "w/": "with",
            "w/o": "without",
            "thru": "through",
            "tho": "though",
            "rn": "right now",
            "gj": "good job",
            "wp": "well played",
            "gg": "good game",
            "glhf": "good luck have fun",
            "nt": "nice try",
            "mb": "my bad",
            "np": "no problem",
            "ty": "thank you",
            "yw": "you're welcome",
            "brb": "be right back",
            "afk": "away from keyboard",
            "ff": "forfeit",
            "kda": "kill death assist",
            "cs": "creep score",
        }
        
        # Agent names (Valorant specific)
        self.agent_names = {
            "brim": "brimstone",
            "kj": "killjoy",
            "kayo": "kay/o",
        }
        
        # Whitelist of names that should NOT be redacted
        self.name_whitelist = {
            # Valorant agents
            "jett", "sage", "phoenix", "sova", "viper", "cypher", "reyna", "killjoy",
            "breach", "omen", "brimstone", "raze", "skye", "yoru", "astra", "kay/o",
            "chamber", "neon", "fade", "harbor", "gekko", "deadlock", "iso", "clove", "vyse","tejo", "waylay"
            # Common map names
            "bind", "haven", "split", "ascent", "icebox", "breeze", "fracture", "pearl",
            "lotus", "sunset", "abyss", "corrode",
            # Common gaming terms
            "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by"
        }
    
    def normalize(self, text: str) -> str:
        """Normalize text for classification"""
        text = text.lower().strip()
        
        # Replace slang
        words = text.split()
        normalized_words = []
        
        for word in words:
            # Check slang map
            if word in self.slang_map:
                normalized_words.append(self.slang_map[word])
            # Check agent names
            elif word in self.agent_names:
                normalized_words.append(self.agent_names[word])
            else:
                normalized_words.append(word)
        
        return " ".join(normalized_words)

class PlinkSignalHandler:
    """Handler for sending signals via plink when negative sentiment is detected"""
    
    def __init__(self, config: Config):
        self.config = config
        self.enabled = config.plink_enabled
        self.port = config.plink_port
        self.file = config.plink_file
        self.count = config.plink_count
        self.device = config.plink_device
        self.plink_path = config.plink_path
        
        # Rate limiting to prevent spam
        self.last_signal_time = 0
        self.min_signal_interval = 2.0  # Minimum 2 seconds between signals
        
        # Cooldown for negative sentiment detections
        self.last_negative_signal_time = 0
        self.negative_signal_cooldown = config.plink_negative_cooldown  # Configurable cooldown for negative sentiment signals
        
        if self.enabled:
            logger.info(f"PlinkSignalHandler initialized: {self.plink_path} -> {self.port}")
            logger.info(f"Negative sentiment cooldown: {self.negative_signal_cooldown}s")
            # Test connection at startup
            if self.test_connection():
                logger.info("Plink connection test passed")
            else:
                logger.warning("Plink connection test failed - signals may not work")
        else:
            logger.info("PlinkSignalHandler disabled")
    
    def is_negative_signal_cooldown_active(self) -> bool:
        """Check if negative sentiment signal cooldown is active"""
        current_time = time.time()
        time_since_last_negative = current_time - self.last_negative_signal_time
        return time_since_last_negative < self.negative_signal_cooldown
    
    def get_negative_cooldown_remaining(self) -> float:
        """Get remaining cooldown time for negative sentiment signals in seconds"""
        current_time = time.time()
        time_since_last_negative = current_time - self.last_negative_signal_time
        remaining = self.negative_signal_cooldown - time_since_last_negative
        return max(0.0, remaining)
    
    def test_connection(self) -> bool:
        """Test if the COM port is accessible"""
        if not self.enabled:
            return False
        
        try:
            # Try to open the COM port briefly
            plink_cmd = [self.plink_path, "-serial", self.port, "-sercfg", "230400,8,n,1", "-batch"]
            process = subprocess.Popen(
                plink_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            
            # Send a simple command and exit immediately
            input_data = "exit\n"
            stdout, stderr = process.communicate(input=input_data, timeout=3)
            
            if process.returncode == 0:
                logger.info(f"COM port {self.port} is accessible")
                return True
            else:
                logger.warning(f"COM port {self.port} test failed: {stderr.strip()}")
                return False
                
        except subprocess.TimeoutExpired:
            logger.warning(f"COM port {self.port} test timed out")
            process.kill()
            return False
        except Exception as e:
            logger.warning(f"COM port {self.port} test error: {e}")
            return False
    
    def send_signal(self, reason: str = "negative_sentiment"):
        """Send signal via plink with rate limiting"""
        logger.info(f"PlinkSignalHandler.send_signal called with reason: {reason}")
        logger.info(f"PlinkSignalHandler enabled: {self.enabled}")
        
        if not self.enabled:
            logger.warning("PlinkSignalHandler is disabled - no signal will be sent")
            return False
        
        # Check for negative sentiment cooldown
        if reason.startswith("negative_sentiment") and self.is_negative_signal_cooldown_active():
            remaining = self.get_negative_cooldown_remaining()
            logger.info(f"Negative sentiment signal cooldown active ({remaining:.1f}s remaining)")
            return False
        
        # Rate limiting
        current_time = time.time()
        if current_time - self.last_signal_time < self.min_signal_interval:
            logger.info(f"Plink signal rate limited (last sent {current_time - self.last_signal_time:.1f}s ago)")
            return False
        
        # Update last signal time before sending to prevent rapid-fire calls
        self.last_signal_time = current_time
        
        # Update negative signal time if this is a negative sentiment signal
        if reason.startswith("negative_sentiment"):
            self.last_negative_signal_time = current_time
            logger.info(f"Negative sentiment signal timestamp updated (cooldown: {self.negative_signal_cooldown}s)")
        
        cmd = f"subghz tx_from_file {self.file} {self.count} {self.device}"
        logger.info(f"Sending plink signal: {cmd} (reason: {reason})")
        logger.info(f"Plink path: {self.plink_path}")
        logger.info(f"Plink port: {self.port}")
        logger.info(f"Plink file: {self.file}")
        
        try:
            # Use Popen for non-blocking execution
            plink_cmd = [self.plink_path, "-serial", self.port, "-sercfg", "230400,8,n,1", "-batch"]
            logger.info(f"Executing plink command: {' '.join(plink_cmd)}")
            
            process = subprocess.Popen(
                plink_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            
            # Send command and immediately close stdin to exit
            input_data = cmd + "\nexit\n"
            logger.info(f"Sending input to plink: {input_data.strip()}")
            stdout, stderr = process.communicate(input=input_data, timeout=5)
            
            logger.info(f"Plink process return code: {process.returncode}")
            if stdout.strip():
                logger.info(f"Plink output: {stdout.strip()}")
            if stderr.strip():
                logger.warning(f"Plink error: {stderr.strip()}")
            
            if process.returncode == 0:
                logger.info("[SUCCESS] Plink signal sent successfully!")
                return True
            else:
                logger.error(f"[ERROR] Plink command failed with return code: {process.returncode}")
                if stderr and "Access is denied" in stderr:
                    logger.error("COM port access denied. Possible solutions:")
                    logger.error("1. Make sure Flipper Zero is connected and powered on")
                    logger.error("2. Check if another application is using the COM port")
                    logger.error("3. Try running as administrator")
                    logger.error("4. Verify the COM port number is correct")
                return False
            
        except subprocess.TimeoutExpired:
            logger.warning("Plink command timed out, but signal was likely sent")
            process.kill()  # Force kill if needed
            return True
        except FileNotFoundError:
            logger.error(f"plink.exe not found at {self.plink_path}")
            logger.error("Please ensure PuTTY is installed and the path is correct")
            return False
        except Exception as e:
            logger.error(f"Plink signal failed: {e}")
            return False
    
    def cleanup(self):
        """Cleanup for plink handler"""
        logger.info("PlinkSignalHandler cleanup completed")

class APIServer:
    """Simple Flask API server for triggering plink signals"""
    
    def __init__(self, plink_handler, port=5000):
        self.plink_handler = plink_handler
        self.port = port
        self.app = Flask(__name__)
        self.app.config['JSONIFY_PRETTYPRINT_REGULAR'] = False
        self.setup_routes()
        logger.info("APIServer initialized with Flask app")
        
    def setup_routes(self):
        logger.info("Setting up Flask routes...")
        
        @self.app.route('/', methods=['GET'])
        def root():
            logger.info("API: root endpoint called")
            return jsonify({"message": "API is working", "endpoints": ["/trigger_plink", "/status"]})
        
        @self.app.route('/trigger_plink', methods=['POST', 'GET'])
        def trigger_plink():
            logger.info("API: trigger_plink endpoint called")
            try:
                success = self.plink_handler.send_signal("mix_it_up_channel_points")
                if success:
                    logger.info("API: Plink signal sent successfully via API")
                    return jsonify({"status": "success", "message": "Plink signal sent successfully"})
                else:
                    logger.warning("API: Plink signal failed or rate limited")
                    return jsonify({"status": "error", "message": "Plink signal failed or rate limited"}), 400
            except Exception as e:
                logger.error(f"API: Error in trigger_plink: {e}")
                return jsonify({"status": "error", "message": str(e)}), 500
        
        @self.app.route('/status', methods=['GET'])
        def status():
            logger.info("API: status endpoint called")
            return jsonify({
                "status": "running",
                "plink_enabled": self.plink_handler.enabled,
                "last_signal_time": getattr(self.plink_handler, 'last_signal_time', 0)
            })
        
        logger.info("Flask routes registered successfully")
    
    def start(self):
        """Start the Flask server in a separate thread"""
        server_thread = threading.Thread(target=self._run_server, daemon=True)
        server_thread.start()
        logger.info(f"API server started on http://localhost:{self.port}")
        
    def _run_server(self):
        """Run the Flask server"""
        logger.info(f"Starting Flask server on host=0.0.0.0, port={self.port}")
        self.app.run(host='0.0.0.0', port=self.port, debug=False, use_reloader=False)

class HUD(tk.Tk):
    """Always-on-top HUD for sentiment display"""
    
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        
        # Window setup
        self.title("Sentiment")
        self.geometry("300x180+10+10")
        self.attributes("-topmost", True)
        self.attributes("-alpha", 0.9)
        self.configure(bg="#1a1a1a")
        
        # Override close button
        self.protocol("WM_DELETE_WINDOW", self.hide)
        
        # Create widgets
        self.create_widgets()
        
        # Colors for each sentiment
        self.colors = {
            SentimentClass.POSITIVE: "#4CAF50",
            SentimentClass.NEGATIVE: "#F44336",
            SentimentClass.NEUTRAL: "#FFC107"
        }
        
        # Labels for each sentiment
        self.labels = {
            SentimentClass.POSITIVE: "Nice",
            SentimentClass.NEGATIVE: "Toxic",
            SentimentClass.NEUTRAL: "Neutral"
        }
        
        # Current sentiment data for feedback
        self.current_sentiment_class = None
        self.current_text = ""
        self.current_confidence = 0.0
        self.feedback_data = []
    
    def create_widgets(self):
        """Create HUD widgets"""
        # Main frame
        main_frame = tk.Frame(self, bg="#1a1a1a")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Create custom progress bar styles
        style = ttk.Style()
        style.theme_use('clam')
        
        # Green style for positive sentiment
        style.configure("Green.Horizontal.TProgressbar",
                       background="#4CAF50",
                       troughcolor="#2E7D32",
                       borderwidth=0,
                       lightcolor="#4CAF50",
                       darkcolor="#4CAF50")
        
        # Red style for toxic sentiment
        style.configure("Red.Horizontal.TProgressbar",
                       background="#F44336",
                       troughcolor="#C62828",
                       borderwidth=0,
                       lightcolor="#F44336",
                       darkcolor="#F44336")
        
        # Yellow style for neutral sentiment
        style.configure("Yellow.Horizontal.TProgressbar",
                       background="#FFC107",
                       troughcolor="#F57F17",
                       borderwidth=0,
                       lightcolor="#FFC107",
                       darkcolor="#FFC107")
        
        # Sentiment label
        self.sentiment_label = tk.Label(
            main_frame,
            text="Nice",
            font=("Arial", 16, "bold"),
            fg="#4CAF50",
            bg="#1a1a1a"
        )
        self.sentiment_label.pack()
        
        # Confidence bar
        self.confidence_var = tk.DoubleVar(value=0.5)
        self.confidence_bar = ttk.Progressbar(
            main_frame,
            variable=self.confidence_var,
            maximum=1.0,
            length=250,
            style="Green.Horizontal.TProgressbar"  # Default to green
        )
        self.confidence_bar.pack(pady=10)
        
        # Text preview
        self.text_label = tk.Label(
            main_frame,
            text="",
            font=("Arial", 10),
            fg="#CCCCCC",
            bg="#1a1a1a",
            wraplength=280
        )
        self.text_label.pack()
        
        # Feedback section
        self.create_feedback_section(main_frame)
    
    def create_feedback_section(self, parent):
        """Create feedback buttons for sentiment correction"""
        # Feedback frame
        feedback_frame = tk.Frame(parent, bg="#1a1a1a")
        feedback_frame.pack(fill=tk.X, pady=(10, 0))
        
        # Feedback label
        tk.Label(feedback_frame, text="Feedback:", fg="white", bg="#1a1a1a", font=("Arial", 9, "bold")).pack(anchor=tk.W)
        
        # Correct/Incorrect buttons
        button_frame = tk.Frame(feedback_frame, bg="#1a1a1a")
        button_frame.pack(fill=tk.X, pady=(5, 0))
        
        self.correct_btn = tk.Button(
            button_frame,
            text="âœ“ Correct",
            command=self.mark_correct,
            bg="#4CAF50",
            fg="white",
            font=("Arial", 8, "bold"),
            relief=tk.FLAT,
            padx=10,
            pady=2
        )
        self.correct_btn.pack(side=tk.LEFT, padx=(0, 5))
        
        self.incorrect_btn = tk.Button(
            button_frame,
            text="âœ— Incorrect",
            command=self.mark_incorrect,
            bg="#F44336",
            fg="white",
            font=("Arial", 8, "bold"),
            relief=tk.FLAT,
            padx=10,
            pady=2
        )
        self.incorrect_btn.pack(side=tk.LEFT, padx=(0, 5))
        
        # Correction buttons (initially hidden)
        self.correction_frame = tk.Frame(feedback_frame, bg="#1a1a1a")
        self.correction_frame.pack(fill=tk.X, pady=(5, 0))
        
        tk.Label(self.correction_frame, text="Should be:", fg="white", bg="#1a1a1a", font=("Arial", 8)).pack(side=tk.LEFT)
        
        self.should_be_positive_btn = tk.Button(
            self.correction_frame,
            text="Nice",
            command=lambda: self.mark_correction(SentimentClass.POSITIVE),
            bg="#4CAF50",
            fg="white",
            font=("Arial", 7),
            relief=tk.FLAT,
            padx=8,
            pady=1
        )
        self.should_be_positive_btn.pack(side=tk.LEFT, padx=(5, 2))
        
        self.should_be_negative_btn = tk.Button(
            self.correction_frame,
            text="Toxic",
            command=lambda: self.mark_correction(SentimentClass.NEGATIVE),
            bg="#F44336",
            fg="white",
            font=("Arial", 7),
            relief=tk.FLAT,
            padx=8,
            pady=1
        )
        self.should_be_negative_btn.pack(side=tk.LEFT, padx=2)
        
        self.should_be_neutral_btn = tk.Button(
            self.correction_frame,
            text="Neutral",
            command=lambda: self.mark_correction(SentimentClass.NEUTRAL),
            bg="#FFC107",
            fg="black",
            font=("Arial", 7),
            relief=tk.FLAT,
            padx=8,
            pady=1
        )
        self.should_be_neutral_btn.pack(side=tk.LEFT, padx=2)
        
        # Initially hide correction buttons
        self.correction_frame.pack_forget()
    
    def update_sentiment(self, sentiment_class: int, confidence: float, text: str = ""):
        """Update HUD display"""
        # Store current sentiment data for feedback
        self.current_sentiment_class = sentiment_class
        self.current_text = text
        self.current_confidence = confidence
        
        # Update labels and colors
        self.sentiment_label.config(
            text=self.labels[sentiment_class],
            fg=self.colors[sentiment_class]
        )
        
        # Update confidence
        self.confidence_var.set(confidence)
        
        # Update confidence bar color based on sentiment
        if sentiment_class == SentimentClass.NEGATIVE:
            # Red bar for toxic sentiment
            self.confidence_bar.configure(style="Red.Horizontal.TProgressbar")
        elif sentiment_class == SentimentClass.NEUTRAL:
            # Yellow bar for neutral sentiment (matches neutral text color)
            self.confidence_bar.configure(style="Yellow.Horizontal.TProgressbar")
        else:
            # Green bar for positive sentiment
            self.confidence_bar.configure(style="Green.Horizontal.TProgressbar")
        
        # Update text preview (truncated)
        if text:
            preview = text[:50] + "..." if len(text) > 50 else text
            self.text_label.config(text=preview)
        
        # Flash effect for toxic detection
        if sentiment_class == SentimentClass.NEGATIVE:
            self.flash_toxic()
    
    def mark_correct(self):
        """Mark current sentiment as correct"""
        if self.current_sentiment_class is not None:
            feedback_entry = {
                "timestamp": time.time(),
                "text": self.current_text,
                "predicted_class": self.current_sentiment_class,
                "predicted_confidence": self.current_confidence,
                "correct": True,
                "correct_class": self.current_sentiment_class
            }
            self.feedback_data.append(feedback_entry)
            self.save_feedback_data()
            logger.info(f"Marked sentiment as CORRECT: '{self.current_text}' -> {self.labels[self.current_sentiment_class]}")
            
            # Visual feedback
            self.correct_btn.config(bg="#2E7D32")  # Darker green
            self.after(1000, lambda: self.correct_btn.config(bg="#4CAF50"))
    
    def mark_incorrect(self):
        """Mark current sentiment as incorrect and show correction options"""
        if self.current_sentiment_class is not None:
            # Show correction buttons
            self.correction_frame.pack(fill=tk.X, pady=(5, 0))
            logger.info(f"Marked sentiment as INCORRECT: '{self.current_text}' -> {self.labels[self.current_sentiment_class]}")
            
            # Visual feedback
            self.incorrect_btn.config(bg="#C62828")  # Darker red
            self.after(1000, lambda: self.incorrect_btn.config(bg="#F44336"))
    
    def mark_correction(self, correct_class: int):
        """Mark what the correct sentiment should be"""
        if self.current_sentiment_class is not None:
            feedback_entry = {
                "timestamp": time.time(),
                "text": self.current_text,
                "predicted_class": self.current_sentiment_class,
                "predicted_confidence": self.current_confidence,
                "correct": False,
                "correct_class": correct_class
            }
            self.feedback_data.append(feedback_entry)
            self.save_feedback_data()
            logger.info(f"Corrected sentiment: '{self.current_text}' -> {self.labels[correct_class]} (was {self.labels[self.current_sentiment_class]})")
            
            # Hide correction buttons
            self.correction_frame.pack_forget()
            
            # Visual feedback on the correction button
            correction_buttons = {
                SentimentClass.POSITIVE: self.should_be_positive_btn,
                SentimentClass.NEGATIVE: self.should_be_negative_btn,
                SentimentClass.NEUTRAL: self.should_be_neutral_btn
            }
            btn = correction_buttons[correct_class]
            original_bg = btn.cget("bg")
            btn.config(bg="#2E7D32" if correct_class == SentimentClass.POSITIVE else "#C62828" if correct_class == SentimentClass.NEGATIVE else "#F57F17")
            self.after(1000, lambda: btn.config(bg=original_bg))
    
    def save_feedback_data(self):
        """Save feedback data to file for training"""
        try:
            import json
            from datetime import datetime
            
            feedback_file = "data/sentiment_feedback.json"
            
            # Load existing data
            try:
                with open(feedback_file, 'r', encoding='utf-8') as f:
                    all_feedback = json.load(f)
            except (FileNotFoundError, json.JSONDecodeError):
                all_feedback = []
            
            # Add new feedback
            all_feedback.extend(self.feedback_data)
            
            # Save back to file
            with open(feedback_file, 'w', encoding='utf-8') as f:
                json.dump(all_feedback, f, indent=2, ensure_ascii=False)
            
            # Clear current feedback data
            self.feedback_data = []
            
            logger.info(f"Saved {len(self.feedback_data)} feedback entries to {feedback_file}")
            
        except Exception as e:
            logger.error(f"Error saving feedback data: {e}")
    
    def flash_toxic(self):
        """Flash effect for toxic detection"""
        original_bg = self.cget("bg")
        self.configure(bg="#660000")
        self.after(100, lambda: self.configure(bg=original_bg))
    
    def hide(self):
        """Hide HUD instead of destroying"""
        self.withdraw()
    
    def show(self):
        """Show HUD"""
        self.deiconify()
    
    def cleanup(self):
        """Comprehensive cleanup for HUD"""
        logger.info("Cleaning up HUD...")
        try:
            # Stop any pending operations
            self.after_cancel("all")
            
            # Destroy the window
            self.destroy()
        except Exception as e:
            logger.error(f"Error cleaning up HUD: {e}")
        logger.info("HUD cleanup completed")

class SentimentAnalyzer:
    """Main sentiment analysis pipeline"""
    
    def __init__(self, config: Config):
        logger.info("=== SentimentAnalyzer.__init__ START ===")
        logger.info(f"SentimentAnalyzer.__init__: config = {config}")
        self.config = config
        self.running = False
        logger.info(f"SentimentAnalyzer.__init__: self.running = {self.running}")
        
        # Initialize components
        logger.info("Initializing sentiment analyzer...")
        
        # Audio components
        logger.info("SentimentAnalyzer.__init__: creating audio buffer")
        buffer_size = BUFFER_SIZE * config.processing_sample_rate
        logger.info(f"SentimentAnalyzer.__init__: buffer_size = {buffer_size}")
        self.audio_buffer = RingBuffer(buffer_size)
        logger.info(f"SentimentAnalyzer.__init__: audio_buffer created = {type(self.audio_buffer)}")
        
        logger.info("SentimentAnalyzer.__init__: creating audio capture")
        self.audio_capture = AudioCapture(config, self.audio_buffer)
        logger.info(f"SentimentAnalyzer.__init__: audio_capture created = {type(self.audio_capture)}")
        
        logger.info("SentimentAnalyzer.__init__: creating VAD processor")
        self.vad = VADProcessor(config)
        logger.info(f"SentimentAnalyzer.__init__: vad created = {type(self.vad)}")
        
        # Processing components
        logger.info("SentimentAnalyzer.__init__: creating ASR processor")
        self.asr = ASRProcessor(config)
        logger.info(f"SentimentAnalyzer.__init__: asr created = {type(self.asr)}")
        
        logger.info("SentimentAnalyzer.__init__: creating classifier")
        self.classifier = ToxicBERTClassifier(config)
        logger.info(f"SentimentAnalyzer.__init__: classifier created = {type(self.classifier)}")
        
        logger.info("SentimentAnalyzer.__init__: creating rule processor")
        self.rules = RuleProcessor()
        logger.info(f"SentimentAnalyzer.__init__: rules created = {type(self.rules)}")
        
        logger.info("SentimentAnalyzer.__init__: creating text normalizer")
        self.normalizer = TextNormalizer()
        logger.info(f"SentimentAnalyzer.__init__: normalizer created = {type(self.normalizer)}")
        
        logger.info("SentimentAnalyzer.__init__: creating smoothing filter")
        self.smoother = SmoothingFilter(config)
        logger.info(f"SentimentAnalyzer.__init__: smoother created = {type(self.smoother)}")
        
        logger.info("SentimentAnalyzer.__init__: creating plink signal handler")
        self.plink_handler = PlinkSignalHandler(config)
        logger.info(f"SentimentAnalyzer.__init__: plink_handler created = {type(self.plink_handler)}")
        
        # Add after: self.plink_handler = PlinkSignalHandler(config)
        logger.info("SentimentAnalyzer.__init__: creating API server")
        self.api_server = APIServer(self.plink_handler, port=5000)
        logger.info(f"SentimentAnalyzer.__init__: api_server created = {type(self.api_server)}")
        
        # UI components
        logger.info("SentimentAnalyzer.__init__: initializing UI components")
        self.hud = None
        logger.info(f"SentimentAnalyzer.__init__: config.show_hud = {config.show_hud}")
        logger.info(f"SentimentAnalyzer.__init__: config.show_debug_gui = {config.show_debug_gui}")
        # Only create HUD if show_hud is True AND debug GUI is not enabled
        if config.show_hud and not config.show_debug_gui:
            logger.info("SentimentAnalyzer.__init__: creating HUD")
            self.hud = HUD(config)
            logger.info(f"SentimentAnalyzer.__init__: hud created = {type(self.hud)}")
            self.hud.withdraw()  # Start hidden
            logger.info("SentimentAnalyzer.__init__: hud withdrawn")
        else:
            if config.show_debug_gui:
                logger.info("SentimentAnalyzer.__init__: HUD disabled (debug GUI enabled)")
            else:
                logger.info("SentimentAnalyzer.__init__: HUD disabled")
            
        # Debug GUI
        logger.info("SentimentAnalyzer.__init__: initializing debug GUI")
        self.debug_gui = None
        logger.info(f"SentimentAnalyzer.__init__: config.show_debug_gui = {config.show_debug_gui}")
        if config.show_debug_gui:
            logger.info("SentimentAnalyzer.__init__: creating debug GUI")
            self.debug_gui = start_debug_gui()
            logger.info(f"SentimentAnalyzer.__init__: debug_gui created = {type(self.debug_gui)}")
            # Wait a moment for GUI to initialize
            logger.info("SentimentAnalyzer.__init__: waiting for GUI initialization")
            time.sleep(0.5)
            logger.info("SentimentAnalyzer.__init__: GUI initialization wait complete")
            # Add debug handler to logger
            logger.info("SentimentAnalyzer.__init__: creating debug handler")
            debug_handler = DebugGUIHandler(self.debug_gui)
            debug_handler.setLevel(logging.INFO)
            # Create a simple formatter for debug GUI
            debug_formatter = logging.Formatter('%(levelname)s: %(message)s')
            debug_handler.setFormatter(debug_formatter)
            logger.addHandler(debug_handler)
            logger.info("SentimentAnalyzer.__init__: debug handler added to logger")
            
            # Set initial status (only if debug_gui was created successfully)
            if self.debug_gui:
                logger.info("SentimentAnalyzer.__init__: setting initial debug GUI status")
                self.debug_gui.update_status("Model Status", "Loading...", "#FFA726")
                logger.info("SentimentAnalyzer.__init__: initial debug GUI status set")
                # Pass debug_gui reference to ASR processor
                logger.info("SentimentAnalyzer.__init__: passing debug_gui to ASR processor")
                self.asr.debug_gui = self.debug_gui
                logger.info("SentimentAnalyzer.__init__: debug_gui passed to ASR processor")
            else:
                logger.warning("SentimentAnalyzer.__init__: debug_gui is None after creation")
        else:
            logger.info("SentimentAnalyzer.__init__: debug GUI disabled")
        
        # Statistics
        self.stats = {
            "total_utterances": 0,
            "positive": 0,
            "negative": 0,
            "neutral": 0,
            "total_latency_ms": 0,
            "max_latency_ms": 0
        }
        
        # Processing thread
        self.process_thread = None
        
        # Register all components with cleanup manager
        cleanup_manager.add_resource(self.audio_capture)
        cleanup_manager.add_resource(self.asr)
        cleanup_manager.add_resource(self.classifier)
        cleanup_manager.add_resource(self.plink_handler)
        cleanup_manager.add_resource(self.api_server)
        cleanup_manager.add_resource(self.hud)
        cleanup_manager.add_resource(self.debug_gui)
        
        # Add custom cleanup callback for threads
        cleanup_manager.add_callback(self._cleanup_threads)
        
    def process_audio_stream(self):
        """Main processing loop - feeds audio directly to ASR without VAD gating"""
        logger.info("Processing thread started")
        
        while self.running:
            try:
                # Read audio from buffer
                available = self.audio_buffer.available()
                frame_size = int(self.config.processing_sample_rate * self.config.frame_duration_ms / 1000)
                if available < frame_size:
                    time.sleep(0.01)
                    continue
                
                # Read frame
                frame = self.audio_buffer.read(frame_size)
                
                # Feed directly to ASR (no VAD gating)
                self.asr.add_audio_chunk(frame)
            
            except Exception as e:
                logger.error(f"Processing error: {e}", exc_info=True)
                time.sleep(0.1)
        
        logger.info("Processing thread stopped")
    
    def _on_text_received(self, text: str, final: bool = True, audio_chunk: np.ndarray = None):
        """Callback for when ASR produces text"""
        if not text.strip():
            return
            
        # Start timing
        t0 = time.time()
        
        logger.debug(f"Transcribed: {text}")
        
        # Normalize text
        normalized = self.normalizer.normalize(text)
        
        # Classify
        t1 = time.time()
        scores = self.classifier.classify([normalized])[0]
        
        # Apply rules
        predicted_class, adjusted_scores = self.rules.apply_rules(normalized, scores)
        
        # Smooth
        final_class, confidence = self.smoother.update(adjusted_scores)
        
        # Apply confidence thresholds - force neutral if confidence is too low
        original_class = final_class
        if final_class == SentimentClass.POSITIVE and confidence < self.config.confidence_threshold_positive:
            final_class = SentimentClass.NEUTRAL
            logger.info(f"Confidence filter: POSITIVE -> NEUTRAL (confidence: {confidence:.3f} < {self.config.confidence_threshold_positive})")
        elif final_class == SentimentClass.NEGATIVE and confidence < self.config.confidence_threshold_negative:
            final_class = SentimentClass.NEUTRAL
            logger.info(f"Confidence filter: NEGATIVE -> NEUTRAL (confidence: {confidence:.3f} < {self.config.confidence_threshold_negative})")
        
        # Calculate latencies
        t2 = time.time()
        total_latency_ms = (t2 - t0) * 1000
        asr_latency_ms = (t1 - t0) * 1000
        nlp_latency_ms = (t2 - t1) * 1000
        
        # Update stats
        self.update_stats(final_class, total_latency_ms)
        
        # Update UI IMMEDIATELY (thread-safe) - DO THIS FIRST!
        if self.hud is not None:
            try:
                self.hud.after(0, lambda: self.hud.update_sentiment(final_class, confidence, text))
            except Exception as e:
                logger.error(f"Error updating HUD from background thread: {e}")
        else:
            logger.debug(f"HUD is None, skipping HUD update. self.hud = {self.hud}")
        
        # Update debug GUI immediately too
        if self.debug_gui:
            try:
                # These methods are thread-safe as they use queues
                self.debug_gui.add_transcript(text, self.get_class_name(final_class), confidence, total_latency_ms)
                self.debug_gui.add_sentiment(self.get_class_name(final_class), confidence)
                self.debug_gui.update_status("Sentiment Analysis", "Running", "#4CAF50")
                
                # Pass audio chunk for training data collection
                if audio_chunk is not None:
                    self.debug_gui.set_current_audio_chunk(audio_chunk)
            except Exception as e:
                logger.error(f"Error updating debug GUI from background thread: {e}")
        
        # Send plink signal if negative sentiment detected (IN BACKGROUND THREAD)
        if final_class == SentimentClass.NEGATIVE and confidence >= self.config.confidence_threshold_negative:
            logger.info(f"Negative sentiment detected! Text: '{text[:50]}...' (confidence: {confidence:.2f}, threshold: {self.config.confidence_threshold_negative})")
            logger.info(f"Plink handler enabled: {self.plink_handler.enabled}")
            
            # Check cooldown before attempting to send signal
            if self.plink_handler.is_negative_signal_cooldown_active():
                remaining = self.plink_handler.get_negative_cooldown_remaining()
                logger.info(f"Negative sentiment signal cooldown active ({remaining:.1f}s remaining) - skipping plink signal")
            else:
                # Send signal in background thread to avoid blocking GUI
                def send_signal_async():
                    try:
                        signal_sent = self.plink_handler.send_signal(f"negative_sentiment_confidence_{confidence:.2f}")
                        if signal_sent:
                            logger.info(f"[SUCCESS] Plink signal sent successfully for negative sentiment: '{text[:50]}...' (confidence: {confidence:.2f})")
                        else:
                            logger.warning(f"[WARNING] Plink signal failed to send for negative sentiment: '{text[:50]}...' (confidence: {confidence:.2f})")
                    except Exception as e:
                        logger.error(f"Error sending plink signal: {e}")
                
                # Start background thread for plink signal
                signal_thread = threading.Thread(target=send_signal_async, daemon=True)
                signal_thread.start()
        elif final_class == SentimentClass.NEGATIVE and confidence < self.config.confidence_threshold_negative:
            logger.info(f"Negative sentiment detected but confidence too low: '{text[:50]}...' (confidence: {confidence:.2f} < {self.config.confidence_threshold_negative})")
        
        # Log
        if self.config.log_transcripts:
            self.log_transcript(text, final_class, confidence, total_latency_ms)
        
        logger.info(
            f"Sentiment: {self.get_class_name(final_class)} "
            f"(conf: {confidence:.2f}, total: {total_latency_ms:.1f}ms, "
            f"asr: {asr_latency_ms:.1f}ms, nlp: {nlp_latency_ms:.1f}ms)"
        )
    
    def get_class_name(self, sentiment_class: int) -> str:
        """Get human-readable class name"""
        names = {
            SentimentClass.POSITIVE: "Nice",
            SentimentClass.NEGATIVE: "Toxic",
            SentimentClass.NEUTRAL: "Neutral"
        }
        return names.get(sentiment_class, "Unknown")
    
    def update_stats(self, sentiment_class: int, latency_ms: float):
        """Update statistics"""
        self.stats["total_utterances"] += 1
        self.stats["total_latency_ms"] += latency_ms
        self.stats["max_latency_ms"] = max(self.stats["max_latency_ms"], latency_ms)
        
        if sentiment_class == SentimentClass.POSITIVE:
            self.stats["positive"] += 1
        elif sentiment_class == SentimentClass.NEGATIVE:
            self.stats["negative"] += 1
        elif sentiment_class == SentimentClass.NEUTRAL:
            self.stats["neutral"] += 1
            
        # Update debug GUI stats
        if self.debug_gui:
            self.debug_gui.stats_queue.put(self.stats.copy())
    
    def log_transcript(self, text: str, sentiment_class: int, confidence: float, latency_ms: float):
        """Log transcript with metadata"""
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "text": text,
            "sentiment": self.get_class_name(sentiment_class),
            "confidence": round(confidence, 3),
            "latency_ms": round(latency_ms, 1)
        }
        
        # Redact names if configured
        if self.config.redact_names:
            # Improved name redaction with whitelist
            def redact_name(match):
                name = match.group(0).lower()
                if name in self.normalizer.name_whitelist:
                    return match.group(0)  # Keep original case
                return '[NAME]'
            log_entry["text"] = re.sub(r'\b[A-Z][a-z]+\b', redact_name, log_entry["text"])
        
        # Write to JSON log
        with open("transcripts.jsonl", "a") as f:
            f.write(json.dumps(log_entry) + "\n")
    
    def start(self):
        """Start the analyzer"""
        logger.info("=== SentimentAnalyzer.start START ===")
        logger.info("Starting sentiment analyzer...")
        logger.info(f"SentimentAnalyzer.start: self.running = {self.running}")
        self.running = True
        logger.info(f"SentimentAnalyzer.start: self.running set to {self.running}")
        
        # Add debug log
        logger.info(f"SentimentAnalyzer.start: self.debug_gui = {self.debug_gui}")
        if self.debug_gui:
            logger.info("SentimentAnalyzer.start: adding debug log to GUI")
            self.debug_gui.add_log("INFO", "Starting sentiment analyzer...")
            logger.info("SentimentAnalyzer.start: debug log added to GUI")
        else:
            logger.info("SentimentAnalyzer.start: no debug GUI available for log")
        
        # Start audio capture
        logger.info("SentimentAnalyzer.start: starting audio capture")
        logger.info(f"SentimentAnalyzer.start: audio_capture = {self.audio_capture}")
        logger.info(f"SentimentAnalyzer.start: audio_capture type = {type(self.audio_capture)}")
        
        # Check if audio_capture has debug_gui reference
        has_debug_gui_attr = hasattr(self.audio_capture, 'debug_gui')
        logger.info(f"SentimentAnalyzer.start: audio_capture has debug_gui attr = {has_debug_gui_attr}")
        if has_debug_gui_attr:
            logger.info(f"SentimentAnalyzer.start: audio_capture.debug_gui = {getattr(self.audio_capture, 'debug_gui', 'NOT_SET')}")
        
        # Pass debug_gui to audio_capture if not already set
        if self.debug_gui and not hasattr(self.audio_capture, 'debug_gui'):
            logger.info("SentimentAnalyzer.start: setting debug_gui on audio_capture")
            self.audio_capture.debug_gui = self.debug_gui
            logger.info("SentimentAnalyzer.start: debug_gui set on audio_capture")
        elif self.debug_gui and hasattr(self.audio_capture, 'debug_gui'):
            logger.info("SentimentAnalyzer.start: audio_capture already has debug_gui")
        else:
            logger.info("SentimentAnalyzer.start: no debug_gui to pass to audio_capture")
        
        try:
            self.audio_capture.start()
            logger.info("SentimentAnalyzer.start: audio capture started successfully")
        except Exception as e:
            logger.error(f"SentimentAnalyzer.start: audio capture failed: {e}")
            raise
        
        # Start ASR streaming
        logger.info("SentimentAnalyzer.start: starting ASR streaming")
        logger.info(f"SentimentAnalyzer.start: asr = {self.asr}")
        logger.info(f"SentimentAnalyzer.start: asr type = {type(self.asr)}")
        try:
            self.asr.start_stream(self.asr.chunk_queue, self._on_text_received)
            logger.info("SentimentAnalyzer.start: ASR streaming started successfully")
        except Exception as e:
            logger.error(f"SentimentAnalyzer.start: ASR streaming failed: {e}")
            raise
        
        # Update ASR status after starting
        logger.info(f"SentimentAnalyzer.start: self.debug_gui = {self.debug_gui}")
        if self.debug_gui:
            logger.info("SentimentAnalyzer.start: updating ASR status to Running")
            try:
                self.debug_gui.update_status("ASR Processing", "Running", "#4CAF50")
                logger.info("SentimentAnalyzer.start: ASR status updated to Running")
            except Exception as e:
                logger.error(f"SentimentAnalyzer.start: failed to update ASR status: {e}")
        else:
            logger.info("SentimentAnalyzer.start: no debug GUI for ASR status update")
        
        # Start processing thread
        logger.info("SentimentAnalyzer.start: creating processing thread")
        self.process_thread = threading.Thread(target=self.process_audio_stream)
        logger.info(f"SentimentAnalyzer.start: process_thread created = {self.process_thread}")
        self.process_thread.daemon = True
        logger.info("SentimentAnalyzer.start: process_thread daemon set to True")
        self.process_thread.start()
        logger.info("SentimentAnalyzer.start: process_thread started")
        
        # Add after: self.process_thread.start()
        logger.info("SentimentAnalyzer.start: starting API server")
        self.api_server.start()
        logger.info("SentimentAnalyzer.start: API server started")
        
        # Update Sentiment Analysis status after starting processing thread
        logger.info(f"SentimentAnalyzer.start: self.debug_gui = {self.debug_gui}")
        if self.debug_gui:
            logger.info("SentimentAnalyzer.start: updating Sentiment Analysis status to Running")
            try:
                self.debug_gui.update_status("Sentiment Analysis", "Running", "#4CAF50")
                logger.info("SentimentAnalyzer.start: Sentiment Analysis status updated to Running")
            except Exception as e:
                logger.error(f"SentimentAnalyzer.start: failed to update Sentiment Analysis status: {e}")
        else:
            logger.info("SentimentAnalyzer.start: no debug GUI for Sentiment Analysis status update")
        
        # Show HUD or Debug GUI
        logger.info(f"SentimentAnalyzer.start: self.debug_gui = {self.debug_gui}")
        logger.info(f"SentimentAnalyzer.start: self.hud = {self.hud}")
        if self.debug_gui:
            logger.info("SentimentAnalyzer.start: showing debug GUI")
            # Show debug GUI but don't run mainloop - let main app handle it
            self.debug_gui.root.deiconify()  # Show the window
        elif self.hud:
            logger.info("SentimentAnalyzer.start: showing HUD")
            self.hud.show()
            self.hud.mainloop()
        else:
            logger.info("SentimentAnalyzer.start: no UI to show")
        
        logger.info("=== SentimentAnalyzer.start END ===")
    
    def _cleanup_threads(self):
        """Clean up all threads"""
        logger.info("Cleaning up threads...")
        
        # Stop the main processing thread
        if hasattr(self, 'process_thread') and self.process_thread:
            try:
                self.process_thread.join(timeout=3)
                if self.process_thread.is_alive():
                    logger.warning("Processing thread did not stop gracefully")
            except Exception as e:
                logger.error(f"Error stopping processing thread: {e}")
        
        # Stop any other threads that might be running
        for thread in threading.enumerate():
            if thread != threading.current_thread() and thread.is_alive():
                try:
                    if hasattr(thread, 'daemon') and thread.daemon:
                        # Daemon threads will be killed automatically
                        continue
                    logger.warning(f"Thread {thread.name} still running")
                except Exception as e:
                    logger.error(f"Error checking thread {thread.name}: {e}")
    
    def stop(self):
        """Stop the analyzer"""
        logger.info("Stopping sentiment analyzer...")
        self.running = False
        
        # Stop audio capture
        if hasattr(self, 'audio_capture') and self.audio_capture:
            self.audio_capture.stop()
        
        # Stop ASR streaming
        if hasattr(self, 'asr') and self.asr:
            self.asr.stop()
        
        # Wait for processing thread
        if hasattr(self, 'process_thread') and self.process_thread:
            self.process_thread.join(timeout=2)
        
        # Print stats
        self.print_stats()
        
        # Close HUD
        if hasattr(self, 'hud') and self.hud:
            self.hud.destroy()
    
    def cleanup(self):
        """Comprehensive cleanup for sentiment analyzer"""
        logger.info("Cleaning up sentiment analyzer...")
        self.stop()
        
        # Clear all references
        self.audio_capture = None
        self.asr = None
        self.classifier = None
        self.plink_handler = None
        self.hud = None
        self.debug_gui = None
        self.process_thread = None
        
        logger.info("Sentiment analyzer cleanup completed")
    
    def print_stats(self):
        """Print session statistics"""
        print("\n=== Session Statistics ===")
        print(f"Total utterances: {self.stats['total_utterances']}")
        
        if self.stats['total_utterances'] > 0:
            print(f"Positive: {self.stats['positive']} ({100*self.stats['positive']/self.stats['total_utterances']:.1f}%)")
            print(f"Negative: {self.stats['negative']} ({100*self.stats['negative']/self.stats['total_utterances']:.1f}%)")
            print(f"Neutral: {self.stats['neutral']} ({100*self.stats['neutral']/self.stats['total_utterances']:.1f}%)")
            
            avg_latency = self.stats['total_latency_ms'] / self.stats['total_utterances']
            print(f"Avg latency: {avg_latency:.1f}ms")
            print(f"Max latency: {self.stats['max_latency_ms']:.1f}ms")

def load_config(config_path: Optional[str] = None) -> Config:
    """Load configuration from file or use defaults"""
    config = Config()
    
    if config_path and Path(config_path).exists():
        with open(config_path, 'r') as f:
            config_dict = json.load(f)
            for key, value in config_dict.items():
                if hasattr(config, key):
                    setattr(config, key, value)
        logger.info(f"Loaded config from {config_path}")
    else:
        logger.info("Using default configuration")
    
    # GPU availability checks with CPU fallbacks
    if config.asr_device == "cuda":
        import torch
        if not torch.cuda.is_available():
            logger.warning("CUDA not available, falling back to CPU for ASR")
            config.asr_device = "cpu"
        else:
            logger.info(f"CUDA available: {torch.cuda.get_device_name(0)}")
    
    if config.classifier_device == "cuda":
        import torch
        if not torch.cuda.is_available():
            logger.warning("CUDA not available, falling back to CPU for classifier")
            config.classifier_device = "cpu"
    
    return config

def setup_signal_handlers(analyzer):
    """Setup comprehensive signal handlers for clean shutdown"""
    def signal_handler(sig, frame):
        logger.info(f"Received signal {sig}, initiating clean shutdown...")
        try:
            if analyzer:
                analyzer.cleanup()
        except Exception as e:
            logger.error(f"Error during signal cleanup: {e}")
        finally:
            cleanup_manager.cleanup()
            sys.exit(0)
    
    # Register signal handlers
    signal.signal(signal.SIGINT, signal_handler)  # Ctrl+C
    signal.signal(signal.SIGTERM, signal_handler)  # Termination signal
    
    # Windows-specific signals
    if hasattr(signal, 'SIGBREAK'):
        signal.signal(signal.SIGBREAK, signal_handler)  # Ctrl+Break on Windows
    
    # Additional cleanup for Windows
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes
            
            # Handle Windows console close events
            def console_handler(ctrl_type):
                if ctrl_type in [0, 2]:  # CTRL_C_EVENT, CTRL_CLOSE_EVENT
                    logger.info("Windows console close event received")
                    signal_handler(signal.SIGTERM, None)
                return True
            
            # Register console control handler
            kernel32 = ctypes.windll.kernel32
            kernel32.SetConsoleCtrlHandler(
                ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)(console_handler),
                True
            )
        except Exception as e:
            logger.debug(f"Could not register Windows console handler: {e}")

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Real-time Voice Sentiment Analysis")
    parser.add_argument("--config", type=str, help="Path to config file")
    parser.add_argument("--no-hud", action="store_true", help="Disable HUD")
    parser.add_argument("--model", type=str, default="large-v3", help="Whisper model to use")
    parser.add_argument("--device", type=int, help="Audio device index")
    parser.add_argument("--list-devices", action="store_true", help="List available audio devices")
    parser.add_argument("--test-devices", action="store_true", help="Test all audio devices for compatibility")
    parser.add_argument("--test-plink", action="store_true", help="Test plink connection to Flipper Zero")
    parser.add_argument("--debug", action="store_true", help="Show debug GUI and enable verbose logging")
    args = parser.parse_args()
    
    # Reconfigure logging based on debug mode
    global logger
    logger = setup_logging(debug_mode=args.debug)
    
    # List devices if requested
    if args.list_devices:
        print("Available audio input devices:")
        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] > 0:
                hostapi_name = sd.query_hostapis()[d["hostapi"]]["name"]
                print(f"  {i}: {d['name']} ({hostapi_name})")
        return
    
    # Test devices if requested
    if args.test_devices:
        working_devices = test_audio_devices()
        if working_devices:
            print("\nRecommended device configurations:")
            for device_idx, name, hostapi, sample_rate in working_devices[:5]:  # Show top 5
                print(f"  Device {device_idx}: {name} ({hostapi}) @ {sample_rate}Hz")
        return
    
    # Test plink connection if requested
    if args.test_plink:
        config = load_config(args.config)
        plink_handler = PlinkSignalHandler(config)
        if plink_handler.test_connection():
            print("âœ… Plink connection test passed!")
            print("Flipper Zero is accessible and ready for signals.")
        else:
            print("âŒ Plink connection test failed!")
            print("Please check:")
            print("1. Flipper Zero is connected and powered on")
            print("2. COM port number is correct")
            print("3. No other application is using the COM port")
            print("4. Try running as administrator")
        return
    
    # Load config
    config = load_config(args.config)
    
    # Override with command line args
    if args.no_hud:
        config.show_hud = False
    if args.model:
        config.asr_model = args.model
    if args.device is not None:
        config.device_index = args.device
    if args.debug:
        config.show_debug_gui = True
    
    # Validate audio configuration
    if not validate_audio_config(config):
        logger.error("Audio configuration validation failed")
        suggest_voiceMeeter_devices()
        logger.info("Try using --list-devices to see available audio devices")
        sys.exit(1)
    
    # Create analyzer
    analyzer = None
    try:
        analyzer = SentimentAnalyzer(config)
        
        # Setup signal handlers
        setup_signal_handlers(analyzer)
        
        # Register analyzer with cleanup manager
        cleanup_manager.add_resource(analyzer)
        
        # Start analyzer
        analyzer.start()
        
        # Run debug GUI mainloop if debug GUI is enabled
        if analyzer.debug_gui:
            logger.info("Starting debug GUI mainloop")
            analyzer.debug_gui.run()
        
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received")
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
    finally:
        # Comprehensive cleanup
        try:
            if analyzer:
                analyzer.cleanup()
        except Exception as e:
            logger.error(f"Error during analyzer cleanup: {e}")
        
        # Final cleanup
        cleanup_manager.cleanup()
        logger.info("Application shutdown complete")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Complete Whisper training pipeline
Runs all steps: prepare data -> create dataset -> train -> evaluate
"""

import subprocess
import logging
import argparse
from pathlib import Path
import sys

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def run_command(cmd, description):
    """Run a shell command and handle errors"""
    logger.info(f"ðŸš€ {description}")
    logger.info(f"Running: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        logger.info(f"âœ… {description} completed successfully")
        return result
    except subprocess.CalledProcessError as e:
        logger.error(f"âŒ {description} failed")
        logger.error(f"Error: {e.stderr}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Complete Whisper training pipeline")
    parser.add_argument("--data-dir", default="data", help="Data directory")
    parser.add_argument("--model-name", default="openai/whisper-large-v3", help="Base model")
    parser.add_argument("--output-dir", default="models/whisper-finetuned", help="Output directory")
    parser.add_argument("--max-steps", type=int, default=500, help="Training steps")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--skip-data-prep", action="store_true", help="Skip data preparation")
    parser.add_argument("--skip-training", action="store_true", help="Skip training (eval only)")
    args = parser.parse_args()
    
    scripts_dir = Path("scripts")
    
    try:
        # Step 1: Prepare data
        if not args.skip_data_prep:
            run_command([
                sys.executable, str(scripts_dir / "prepare_whisper_data.py"),
                "--data-dir", args.data_dir,
                "--output-dir", "data/whisper_training"
            ], "Preparing training data")
        
        # Step 2: Create HuggingFace dataset
        run_command([
            sys.executable, str(scripts_dir / "create_whisper_dataset.py"),
            "--data-dir", "data/whisper_training",
            "--output-dir", "data/whisper_hf_dataset",
            "--model-name", args.model_name
        ], "Creating HuggingFace dataset")
        
        # Step 3: Train model
        if not args.skip_training:
            run_command([
                sys.executable, str(scripts_dir / "train_whisper.py"),
                "--dataset-path", "data/whisper_hf_dataset",
                "--output-dir", args.output_dir,
                "--model-name", args.model_name,
                "--max-steps", str(args.max_steps),
                "--batch-size", str(args.batch_size)
            ], "Training Whisper model")
        
        # Step 4: Evaluate model
        if Path(args.output_dir).exists():
            run_command([
                sys.executable, str(scripts_dir / "evaluate_whisper.py"),
                "--model-path", args.output_dir,
                "--dataset-path", "data/whisper_hf_dataset",
                "--output-dir", "evaluation_results",
                "--baseline-model", args.model_name
            ], "Evaluating trained model")
        
        print(f"\nðŸŽ‰ Complete pipeline finished successfully!")
        print(f"ðŸ“ Trained model: {args.output_dir}")
        print(f"ðŸ“Š Evaluation results: evaluation_results/")
        
    except KeyboardInterrupt:
        logger.info("Pipeline interrupted by user")
        sys.exit(1)

if __name__ == "__main__":
    main()

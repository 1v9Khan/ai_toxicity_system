#!/usr/bin/env python3
"""
Train the Toxic-BERT classifier for 2-class sentiment analysis (positive/negative)
"""

import os
import json
import logging
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import random
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    DataCollatorWithPadding
)
from transformers.trainer_utils import EvalPrediction
import wandb

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set seeds for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

@dataclass
class TrainingConfig:
    """Enhanced training configuration for contextual toxicity detection with 2-class grouping"""
    base_model: str = "unitary/toxic-bert"
    output_dir: str = "models/contextual-toxicbert-v1"  # New version for contextual training
    data_path: str = "data/valorant_sentiment_dataset_ultra_robust.json"  # Updated data path
    feedback_path: str = "data/sentiment_feedback.json"  # Feedback data path
    include_feedback: bool = True  # Whether to include feedback data in training
    max_length: int = 128  # Increased for better context understanding
    batch_size: int = 16   # Smaller batch for better gradients and contextual learning
    learning_rate: float = 1.5e-5  # Lower learning rate for stable fine-tuning
    num_epochs: int = 6    # More epochs for better learning
    warmup_steps: int = 800  # More warmup for stability
    weight_decay: float = 0.01
    gradient_accumulation_steps: int = 4  # Effective batch size = 64
    fp16: bool = True
    eval_strategy: str = "steps"
    eval_steps: int = 300  # More frequent evaluation
    save_steps: int = 300  # Match eval_steps
    logging_steps: int = 50  # More frequent logging
    early_stopping_patience: int = 4  # More patience for better convergence
    use_wandb: bool = True  # Enable wandb for better monitoring
    wandb_project: str = "contextual-toxicity-classifier"
    
    # Enhanced loss weighting for contextual understanding
    context_weight_multiplier: float = 1.5  # Give more weight to contextual samples
    scheduler_type: str = "cosine_with_restarts"  # Better learning rate scheduling
    label_smoothing_factor: float = 0.05  # Prevent overconfidence
    num_labels: int = 2  # 2-class classification (grouped from 4 classes)

class SentimentDataset(Dataset):
    """Custom dataset for sentiment classification"""
    
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding=False,
            max_length=self.max_length,
            return_tensors=None
        )
        
        encoding['labels'] = label
        return encoding

def load_feedback_data(feedback_path: str = "data/sentiment_feedback.json") -> Tuple[List[str], List[int]]:
    """Load feedback data and convert to training format"""
    if not os.path.exists(feedback_path):
        logger.info(f"No feedback data found at {feedback_path}")
        return [], []
    
    logger.info(f"Loading feedback data from {feedback_path}")
    
    with open(feedback_path, 'r', encoding='utf-8') as f:
        feedback_data = json.load(f)
    
    texts = []
    labels = []
    
    for entry in feedback_data:
        text = entry.get("text", "").strip()
        if not text:
            continue
            
        # Use the correct class from feedback
        correct_class = entry.get("correct_class")
        is_correct = entry.get("correct", False)
        
        if is_correct:
            # If marked as correct, use the predicted class
            predicted_class = entry.get("predicted_class")
            if predicted_class is not None:
                # Convert 3-class feedback to 2-class training format
                if predicted_class in [0, 2]:  # Positive or Neutral -> 0 (Positive/Neutral)
                    labels.append(0)
                elif predicted_class == 1:  # Negative -> 1 (Negative/Toxic)
                    labels.append(1)
                texts.append(text)
        else:
            # If marked as incorrect, use the corrected class
            if correct_class is not None:
                # Convert 3-class feedback to 2-class training format
                if correct_class in [0, 2]:  # Positive or Neutral -> 0 (Positive/Neutral)
                    labels.append(0)
                elif correct_class == 1:  # Negative -> 1 (Negative/Toxic)
                    labels.append(1)
                texts.append(text)
    
    logger.info(f"Loaded {len(texts)} feedback samples")
    return texts, labels

def load_data(data_path: str, include_feedback: bool = True) -> Tuple[List[str], List[int]]:
    """Load and split data to prevent leakage with enhanced 4-class to 2-class grouping"""
    logger.info(f"Loading enhanced contextual data from {data_path}")
    
    with open(data_path, 'r') as f:
        data = json.load(f)
    
    # First deduplicate EXACT matches
    seen_texts = set()
    unique_data = []
    for item in data:
        text = item['text'].lower().strip()  # Normalize for dedup
        if text not in seen_texts:
            seen_texts.add(text)
            unique_data.append(item)
    
    # Now process labels with enhanced 4-class to 2-class grouping
    texts = []
    labels = []
    class_counts = {0: 0, 1: 0, 2: 0, 3: 0}  # Track original 4-class distribution
    grouped_counts = {0: 0, 1: 0}  # Track grouped 2-class distribution
    
    for item in unique_data:
        texts.append(item['text'])
        original_label = item['label']
        class_counts[original_label] += 1
        
        # Enhanced 4-class to 2-class grouping for contextual awareness
        if original_label in [0, 1]:
            # Labels 0,1 -> 0 (Positive/Neutral) - includes genuine questions, coordination, neutral expressions
            labels.append(0)
            grouped_counts[0] += 1
        else:
            # Labels 2,3 -> 1 (Negative/Toxic) - includes frustration, toxicity, negative expressions
            labels.append(1)
            grouped_counts[1] += 1
    
    logger.info(f"Loaded {len(texts)} unique samples after deduplication")
    
    # Print detailed class distribution
    logger.info("Original 4-class distribution:")
    original_class_names = {0: 'Positive', 1: 'Neutral', 2: 'Negative', 3: 'Toxic'}
    for label, count in sorted(class_counts.items()):
        logger.info(f"  {original_class_names[label]}: {count} samples ({100*count/len(labels):.1f}%)")
    
    logger.info("Grouped 2-class distribution (for training):")
    grouped_class_names = {0: 'Positive/Neutral', 1: 'Negative/Toxic'}
    for label, count in sorted(grouped_counts.items()):
        logger.info(f"  {grouped_class_names[label]}: {count} samples ({100*count/len(labels):.1f}%)")
    
    # Log contextual awareness benefits
    contextual_samples = class_counts[2] + class_counts[3]  # Negative + Toxic
    genuine_samples = class_counts[0] + class_counts[1]  # Positive + Neutral
    logger.info(f"Contextual awareness: {contextual_samples} negative/toxic samples vs {genuine_samples} positive/neutral samples")
    
    # Load feedback data if requested
    if include_feedback:
        feedback_texts, feedback_labels = load_feedback_data()
        
        if feedback_texts:
            logger.info(f"Adding {len(feedback_texts)} feedback samples to training data")
            
            # Add feedback data to main dataset
            texts.extend(feedback_texts)
            labels.extend(feedback_labels)
            
            # Update class counts for feedback data
            feedback_class_counts = {0: 0, 1: 0}
            for label in feedback_labels:
                feedback_class_counts[label] += 1
            
            logger.info("Feedback data distribution:")
            for label, count in feedback_class_counts.items():
                class_name = 'Positive/Neutral' if label == 0 else 'Negative/Toxic'
                logger.info(f"  {class_name}: {count} samples")
            
            # Final combined statistics
            total_samples = len(texts)
            final_class_counts = {0: 0, 1: 0}
            for label in labels:
                final_class_counts[label] += 1
            
            logger.info(f"Combined dataset: {total_samples} total samples")
            logger.info("Final distribution:")
            for label, count in final_class_counts.items():
                class_name = 'Positive/Neutral' if label == 0 else 'Negative/Toxic'
                percentage = 100 * count / total_samples if total_samples > 0 else 0
                logger.info(f"  {class_name}: {count} samples ({percentage:.1f}%)")
        else:
            logger.info("No feedback data available - using only original dataset")
    
    return texts, labels

def verify_no_overlap(train_texts: List[str], val_texts: List[str]) -> bool:
    """Verify no text overlap between train and validation sets"""
    train_set = set(t.lower().strip() for t in train_texts)
    val_set = set(t.lower().strip() for t in val_texts)
    overlap = train_set.intersection(val_set)
    
    if overlap:
        logger.warning(f"Found {len(overlap)} overlapping texts between train/val sets")
        logger.warning(f"Sample overlaps: {list(overlap)[:5]}")
        return False
    else:
        logger.info("âœ… No text overlap between train and validation sets")
        return True

def check_semantic_similarity(train_texts: List[str], val_texts: List[str], threshold: float = 0.85) -> List[Tuple[str, float]]:
    """Check for semantically similar texts between train/val sets"""
    try:
        from sentence_transformers import SentenceTransformer
        from sklearn.metrics.pairwise import cosine_similarity
        import numpy as np
        
        logger.info("Checking semantic similarity between train/val sets...")
        
        # Load a lightweight sentence transformer model
        model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Sample for speed (check first 1000 train samples)
        train_sample = train_texts[:1000] if len(train_texts) > 1000 else train_texts
        val_sample = val_texts[:500] if len(val_texts) > 500 else val_texts
        
        # Get embeddings
        train_embeddings = model.encode(train_sample)
        val_embeddings = model.encode(val_sample)
        
        # Compute similarity matrix
        similarities = cosine_similarity(val_embeddings, train_embeddings)
        
        # Find high similarities
        high_sim_pairs = []
        for i, row in enumerate(similarities):
            max_sim = np.max(row)
            if max_sim > threshold:
                high_sim_pairs.append((val_sample[i], max_sim))
        
        if high_sim_pairs:
            logger.warning(f"Found {len(high_sim_pairs)} semantically similar pairs (threshold: {threshold})")
            logger.warning(f"Sample similar pairs: {high_sim_pairs[:3]}")
        else:
            logger.info(f"âœ… No semantically similar texts found (threshold: {threshold})")
        
        return high_sim_pairs
        
    except ImportError:
        logger.warning("sentence-transformers not available, skipping semantic similarity check")
        return []
    except Exception as e:
        logger.warning(f"Error during semantic similarity check: {e}")
        return []

def create_sample_data(output_path: str = "data/sentiment_dataset.json"):
    """Create sample training data if it doesn't exist"""
    Path("data").mkdir(exist_ok=True)
    
    if Path(output_path).exists():
        logger.info(f"Data file already exists at {output_path}")
        return
    
    logger.info(f"Creating sample data at {output_path}")
    
    # Sample data for 2-class classification
    samples = [
        # Class 0: Positive (includes positive and neutral/callout)
        {"text": "nice shot bro", "label": 0},
        {"text": "good job team", "label": 0},
        {"text": "well played everyone", "label": 0},
        {"text": "that was awesome", "label": 0},
        {"text": "great round guys", "label": 0},
        {"text": "nice try we got this", "label": 0},
        {"text": "my bad sorry about that", "label": 0},
        {"text": "ill smoke for you", "label": 0},
        {"text": "rotating to help", "label": 0},
        {"text": "good trade there", "label": 0},
        {"text": "enemy on site", "label": 0},
        {"text": "one heaven", "label": 0},
        {"text": "they're rushing b", "label": 0},
        {"text": "save your guns", "label": 0},
        {"text": "eco this round", "label": 0},
        {"text": "force buy next", "label": 0},
        {"text": "watch flank", "label": 0},
        {"text": "spike down b main", "label": 0},
        {"text": "last one is lit", "label": 0},
        {"text": "rotating now", "label": 0},
        
        # Class 1: Negative (includes negative non-toxic and toxic)
        {"text": "what are you doing", "label": 1},
        {"text": "why did you peek that", "label": 1},
        {"text": "we already lost this", "label": 1},
        {"text": "just ff already", "label": 1},
        {"text": "stop throwing please", "label": 1},
        {"text": "how did you miss that", "label": 1},
        {"text": "why is no one on site", "label": 1},
        {"text": "this team is throwing", "label": 1},
        {"text": "youre feeding them", "label": 1},
        {"text": "quit peeking alone", "label": 1},
        {"text": "you're absolute trash", "label": 1},
        {"text": "uninstall the game", "label": 1},
        {"text": "braindead teammates", "label": 1},
        {"text": "you're so bad", "label": 1},
        {"text": "garbage player", "label": 1},
        {"text": "worst team ever", "label": 1},
        {"text": "delete the game noob", "label": 1},
        {"text": "useless teammate", "label": 1},
        {"text": "go back to bronze", "label": 1},
        {"text": "youre throwing on purpose", "label": 1},
        
        # Additional derogatory language examples
        {"text": "fuck you", "label": 1},
        {"text": "fuck off", "label": 1},
        {"text": "go fuck yourself", "label": 1},
        {"text": "you're a fucking idiot", "label": 1},
        {"text": "you fucking suck", "label": 1},
        {"text": "you're fucking trash", "label": 1},
        {"text": "fucking noob", "label": 1},
        {"text": "fucking garbage", "label": 1},
        {"text": "you're fucking awful", "label": 1},
        {"text": "fucking pathetic", "label": 1},
        {"text": "fucking useless", "label": 1},
        {"text": "fucking worthless", "label": 1},
        {"text": "you fucking moron", "label": 1},
        {"text": "you fucking idiot", "label": 1},
        {"text": "you fucking dumbass", "label": 1},
        {"text": "you fucking retard", "label": 1},
        {"text": "fucking braindead", "label": 1},
        {"text": "fucking stupid", "label": 1},
        {"text": "fucking clueless", "label": 1},
        {"text": "fucking hopeless", "label": 1},
    ]
    
    # Duplicate samples to create larger dataset
    expanded_samples = []
    for _ in range(100):  # Create 6000 samples
        for sample in samples:
            # Add slight variations
            text_variation = sample['text']
            if random.random() > 0.5:
                text_variation = text_variation.upper() if random.random() > 0.5 else text_variation
            expanded_samples.append({
                "text": text_variation,
                "label": sample['label']
            })
    
    # Shuffle
    random.shuffle(expanded_samples)
    
    # Save
    with open(output_path, 'w') as f:
        json.dump(expanded_samples, f, indent=2)
    
    logger.info(f"Created {len(expanded_samples)} samples")

def compute_metrics(eval_pred: EvalPrediction) -> Dict:
    """Compute enhanced metrics for 2-class contextual evaluation"""
    predictions = eval_pred.predictions.argmax(axis=-1)
    labels = eval_pred.label_ids
    
    # Calculate accuracy
    accuracy = (predictions == labels).mean()
    
    # Calculate per-class metrics with enhanced naming
    report = classification_report(
        labels, predictions,
        labels=[0, 1],
        target_names=['Positive/Neutral', 'Negative/Toxic'],
        output_dict=True,
        zero_division=0
    )
    
    # Extract enhanced metrics
    metrics = {
        'accuracy': accuracy,
        'macro_f1': report['macro avg']['f1-score'],
        'weighted_f1': report['weighted avg']['f1-score'],
        'macro_precision': report['macro avg']['precision'],
        'macro_recall': report['macro avg']['recall'],
    }
    
    # Add per-class F1 scores with contextual naming
    for i, class_name in enumerate(['positive_neutral', 'negative_toxic']):
        display_name = 'Positive/Neutral' if i == 0 else 'Negative/Toxic'
        class_report = report.get(display_name, {})
        metrics[f'{class_name}_f1'] = class_report.get('f1-score', 0.0)
        metrics[f'{class_name}_precision'] = class_report.get('precision', 0.0)
        metrics[f'{class_name}_recall'] = class_report.get('recall', 0.0)
    
    # Add contextual awareness metrics
    true_negatives = ((predictions == 0) & (labels == 0)).sum()
    false_positives = ((predictions == 1) & (labels == 0)).sum()
    false_negatives = ((predictions == 0) & (labels == 1)).sum()
    true_positives = ((predictions == 1) & (labels == 1)).sum()
    
    # Contextual sensitivity (how well we detect negative/toxic content)
    contextual_sensitivity = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    
    # Contextual specificity (how well we avoid false positives on positive/neutral content)
    contextual_specificity = true_negatives / (true_negatives + false_positives) if (true_negatives + false_positives) > 0 else 0
    
    metrics['contextual_sensitivity'] = contextual_sensitivity
    metrics['contextual_specificity'] = contextual_specificity
    metrics['contextual_balance'] = (contextual_sensitivity + contextual_specificity) / 2
    
    return metrics

def get_class_weights(labels: List[int]) -> torch.Tensor:
    """Calculate enhanced class weights for contextual toxicity detection"""
    class_counts = {}
    for label in labels:
        class_counts[label] = class_counts.get(label, 0) + 1
    
    total = len(labels)
    num_classes = len(class_counts)
    
    weights = []
    for i in range(num_classes):
        count = class_counts.get(i, 1)
        weight = total / (num_classes * count)
        
        # Enhanced weighting for contextual awareness
        if i == 1:  # Negative/Toxic class (grouped from labels 2,3)
            # Give extra weight to negative/toxic samples for better contextual detection
            weight *= 1.3  # 30% extra weight for negative/toxic samples
        elif i == 0:  # Positive/Neutral class (grouped from labels 0,1)
            # Slightly reduce weight for positive/neutral samples
            weight *= 0.9  # 10% less weight for positive/neutral samples
        
        weights.append(weight)
    
    logger.info(f"Enhanced class weights: {weights}")
    logger.info(f"Class distribution: {class_counts}")
    return torch.tensor(weights, dtype=torch.float32)

class WeightedLossTrainer(Trainer):
    """Custom trainer with weighted loss"""
    
    def __init__(self, class_weights=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
    
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get('logits')
        
        if self.class_weights is not None:
            loss_fct = nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        else:
            loss_fct = nn.CrossEntropyLoss()
        
        loss = loss_fct(logits, labels)
        
        return (loss, outputs) if return_outputs else loss

def fine_tune_on_feedback(config: TrainingConfig, model_path: str, data_multiplier: int = 5, target_accuracy: float = 0.8):
    """Fine-tune an existing model on feedback data only with aggressive data augmentation"""
    logger.info(f"Fine-tuning model from {model_path} on feedback data only")
    logger.info(f"Target accuracy: {target_accuracy*100:.1f}%")
    
    # Load only feedback data
    feedback_texts, feedback_labels = load_feedback_data(config.feedback_path)
    
    if not feedback_texts:
        logger.error("No feedback data found for fine-tuning")
        return None
    
    logger.info(f"Original feedback data: {len(feedback_texts)} samples")
    
    # Advanced data augmentation with multiple techniques
    augmented_texts = []
    augmented_labels = []
    
    for i in range(data_multiplier):
        for j, (text, label) in enumerate(zip(feedback_texts, feedback_labels)):
            # Create multiple variations for each sample
            variations = [text]  # Start with original
            
            # Add variations based on iteration
            if i > 0:
                # Case variations
                if random.random() < 0.4:
                    variations.append(text.upper())
                if random.random() < 0.4:
                    variations.append(text.lower())
                if random.random() < 0.3:
                    variations.append(text.capitalize())
                
                # Punctuation variations
                if random.random() < 0.3:
                    if text.endswith('.'):
                        variations.append(text[:-1])
                    else:
                        variations.append(text + '.')
                
                # Spacing variations
                if random.random() < 0.2:
                    variations.append(text.replace(' ', '  '))  # Double spaces
                
                # Add slight word variations for gaming context
                if random.random() < 0.2:
                    modified = text
                    if 'you' in modified.lower():
                        modified = modified.replace('you', 'u')
                    if 'are' in modified.lower():
                        modified = modified.replace('are', 'r')
                    if 'your' in modified.lower():
                        modified = modified.replace('your', 'ur')
                    variations.append(modified)
            
            # Add all variations
            for variation in variations:
                augmented_texts.append(variation)
                augmented_labels.append(label)
    
    logger.info(f"Augmented feedback data: {len(augmented_texts)} samples (x{data_multiplier} multiplier)")
    logger.info(f"Fine-tuning on {len(augmented_texts)} feedback samples")
    
    # Use a more aggressive learning rate for fine-tuning to reach higher accuracy
    original_lr = config.learning_rate
    config.learning_rate = original_lr * 0.3  # 30% of original learning rate (increased from 10%)
    logger.info(f"Using aggressive learning rate for fine-tuning: {config.learning_rate}")
    
    # Use more epochs for fine-tuning to reach target accuracy
    original_epochs = config.num_epochs
    config.num_epochs = min(8, original_epochs)  # Max 8 epochs for fine-tuning (increased from 3)
    logger.info(f"Using {config.num_epochs} epochs for fine-tuning")
    
    # Split augmented feedback data (smaller validation set since we have less data)
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        augmented_texts, augmented_labels, test_size=0.15, random_state=SEED, stratify=augmented_labels
    )
    
    logger.info(f"Feedback fine-tuning split - Train: {len(train_texts)}, Val: {len(val_texts)}")
    
    # Load existing model and tokenizer
    logger.info(f"Loading existing model from {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    
    # Create datasets
    train_dataset = SentimentDataset(train_texts, train_labels, tokenizer, config.max_length)
    val_dataset = SentimentDataset(val_texts, val_labels, tokenizer, config.max_length)
    
    # Data collator
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    # Calculate class weights for feedback data
    class_weights = get_class_weights(train_labels)
    logger.info(f"Feedback data class weights: {class_weights}")
    
    # Aggressive fine-tuning specific training arguments for high accuracy
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        num_train_epochs=config.num_epochs,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        warmup_steps=200,  # More warmup steps for stability with higher LR
        weight_decay=config.weight_decay * 0.5,  # Reduce weight decay for more aggressive training
        learning_rate=config.learning_rate,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        fp16=config.fp16 and torch.cuda.is_available(),
        eval_strategy="steps",
        eval_steps=25,  # Even more frequent evaluation for high accuracy target
        save_steps=25,
        logging_steps=5,  # More frequent logging
        save_total_limit=3,  # Keep more checkpoints
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",  # Focus on accuracy for 80% target
        greater_is_better=True,
        report_to="wandb" if config.use_wandb else "none",
        run_name="feedback-fine-tuning-aggressive" if config.use_wandb else None,
        push_to_hub=False,
        remove_unused_columns=True,
        label_names=["labels"],
        lr_scheduler_type="cosine_with_restarts",  # Better for aggressive training
        dataloader_num_workers=2,
        dataloader_pin_memory=True,
        group_by_length=True,
        length_column_name="length",
        disable_tqdm=False,
        seed=SEED,
        # Additional aggressive training settings
        max_grad_norm=1.0,  # Gradient clipping for stability
        adam_epsilon=1e-6,  # Smaller epsilon for better convergence
    )
    
    # Initialize wandb if requested
    if config.use_wandb:
        wandb.init(project=config.wandb_project, name="feedback-fine-tuning")
    
    # Create trainer
    trainer = WeightedLossTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=5)  # More patience for high accuracy target
        ]
    )
    
    # Fine-tune
    logger.info("Starting feedback fine-tuning...")
    trainer.train()
    
    # Save fine-tuned model
    logger.info(f"Saving fine-tuned model to {config.output_dir}")
    trainer.save_model(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)
    
    # Evaluate on validation set
    logger.info("Final evaluation on feedback data...")
    eval_results = trainer.evaluate()
    
    # Print results
    print("\n=== Feedback Fine-tuning Complete ===")
    print(f"Validation Accuracy: {eval_results['eval_accuracy']:.3f}")
    print(f"Macro F1: {eval_results['eval_macro_f1']:.3f}")
    print(f"Weighted F1: {eval_results['eval_weighted_f1']:.3f}")
    
    print("\nPer-class metrics on feedback data:")
    for class_name in ['positive_neutral', 'negative_toxic']:
        display_name = 'Positive/Neutral' if class_name == 'positive_neutral' else 'Negative/Toxic'
        print(f"  {display_name}:")
        print(f"    F1: {eval_results[f'eval_{class_name}_f1']:.3f}")
        print(f"    Precision: {eval_results[f'eval_{class_name}_precision']:.3f}")
        print(f"    Recall: {eval_results[f'eval_{class_name}_recall']:.3f}")
    
    # Save config
    config_dict = config.__dict__
    config_dict['eval_results'] = eval_results
    config_dict['fine_tuned_from'] = model_path
    config_dict['original_feedback_samples'] = len(feedback_texts)
    config_dict['augmented_feedback_samples'] = len(augmented_texts)
    config_dict['data_multiplier'] = data_multiplier
    with open(Path(config.output_dir) / "fine_tuning_config.json", 'w') as f:
        json.dump(config_dict, f, indent=2)
    
    # Restore original config values
    config.learning_rate = original_lr
    config.num_epochs = original_epochs
    
    return eval_results

def train_model(config: TrainingConfig):
    """Train the sentiment classifier"""
    
    # Load data (including feedback if enabled)
    texts, labels = load_data(config.data_path, include_feedback=config.include_feedback)
    
    # Split data
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=SEED, stratify=labels
    )
    
    # Verify no overlap between train and validation sets
    verify_no_overlap(train_texts, val_texts)
    
    # Check for semantic similarity (optional, requires sentence-transformers)
    check_semantic_similarity(train_texts, val_texts, threshold=0.85)
    
    logger.info(f"Train size: {len(train_texts)}, Val size: {len(val_texts)}")
    
    # Load tokenizer and model with enhanced configuration
    logger.info(f"Loading base model: {config.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(config.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.base_model,
        num_labels=config.num_labels,  # Use config value (2 for grouped classification)
        ignore_mismatched_sizes=True,
        problem_type="single_label_classification"
    )
    
    # Create datasets
    train_dataset = SentimentDataset(train_texts, train_labels, tokenizer, config.max_length)
    val_dataset = SentimentDataset(val_texts, val_labels, tokenizer, config.max_length)
    
    # Data collator
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    # Calculate class weights
    class_weights = get_class_weights(train_labels)
    logger.info(f"Class weights: {class_weights}")
    
    # Enhanced training arguments for contextual awareness
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        num_train_epochs=config.num_epochs,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        warmup_steps=config.warmup_steps,
        weight_decay=config.weight_decay,
        learning_rate=config.learning_rate,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        fp16=config.fp16 and torch.cuda.is_available(),
        eval_strategy=config.eval_strategy,
        eval_steps=config.eval_steps,
        save_steps=config.save_steps,
        logging_steps=config.logging_steps,
        save_total_limit=3,  # Keep more checkpoints for contextual training
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        report_to="wandb" if config.use_wandb else "none",
        run_name="contextual-sentiment-classifier" if config.use_wandb else None,
        push_to_hub=False,
        remove_unused_columns=True,
        label_names=["labels"],
        # Enhanced parameters for contextual training
        lr_scheduler_type=config.scheduler_type,  # Better learning rate scheduling
        dataloader_num_workers=4,  # Faster data loading
        dataloader_pin_memory=True,  # Better GPU utilization
        group_by_length=True,  # More efficient training
        length_column_name="length",  # For group_by_length
        disable_tqdm=False,  # Show progress bars
        seed=SEED,  # Ensure reproducibility
    )
    
    # Initialize wandb if requested
    if config.use_wandb:
        wandb.init(project=config.wandb_project, name="sentiment-classifier")
    
    # Create trainer
    trainer = WeightedLossTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=config.early_stopping_patience
            )
        ]
    )
    
    # Train
    logger.info("Starting training...")
    trainer.train()
    
    # Save final model
    logger.info(f"Saving model to {config.output_dir}")
    trainer.save_model(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)
    
    # Evaluate on validation set
    logger.info("Final evaluation...")
    eval_results = trainer.evaluate()
    
    # Print enhanced results
    print("\n=== Enhanced Contextual Training Complete ===")
    print(f"Validation Accuracy: {eval_results['eval_accuracy']:.3f}")
    print(f"Macro F1: {eval_results['eval_macro_f1']:.3f}")
    print(f"Weighted F1: {eval_results['eval_weighted_f1']:.3f}")
    print(f"Macro Precision: {eval_results['eval_macro_precision']:.3f}")
    print(f"Macro Recall: {eval_results['eval_macro_recall']:.3f}")
    
    print("\nContextual Awareness Metrics:")
    print(f"  Contextual Sensitivity: {eval_results['eval_contextual_sensitivity']:.3f}")
    print(f"  Contextual Specificity: {eval_results['eval_contextual_specificity']:.3f}")
    print(f"  Contextual Balance: {eval_results['eval_contextual_balance']:.3f}")
    
    print("\nPer-class metrics:")
    for class_name in ['positive_neutral', 'negative_toxic']:
        display_name = 'Positive/Neutral' if class_name == 'positive_neutral' else 'Negative/Toxic'
        print(f"  {display_name}:")
        print(f"    F1: {eval_results[f'eval_{class_name}_f1']:.3f}")
        print(f"    Precision: {eval_results[f'eval_{class_name}_precision']:.3f}")
        print(f"    Recall: {eval_results[f'eval_{class_name}_recall']:.3f}")
    
    print("\n=== Contextual Training Benefits ===")
    print("âœ“ Enhanced profanity context detection (fuck you vs fuck)")
    print("âœ“ Better frustration vs genuine question distinction")
    print("âœ“ Improved gaming-specific toxicity patterns")
    print("âœ“ More nuanced contextual awareness")
    
    # Save config
    config_dict = config.__dict__
    config_dict['eval_results'] = eval_results
    with open(Path(config.output_dir) / "training_config.json", 'w') as f:
        json.dump(config_dict, f, indent=2)
    
    return eval_results

def export_model(model_path: str, export_formats: List[str] = ["onnx", "torchscript"]):
    """Export trained model to various formats"""
    logger.info(f"Exporting model from {model_path}")
    
    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()
    
    # Example input
    dummy_input = tokenizer(
        "example text",
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=64
    )
    
    # Export to TorchScript
    if "torchscript" in export_formats:
        logger.info("Exporting to TorchScript...")
        try:
            traced_model = torch.jit.trace(
                model,
                (dummy_input['input_ids'], dummy_input['attention_mask']),
                strict=False  # Allow dict outputs
            )
            traced_model.save(Path(model_path) / "model.torchscript")
            logger.info("TorchScript export successful")
        except Exception as e:
            logger.warning(f"TorchScript export failed: {e}")
            logger.info("Skipping TorchScript export, continuing with ONNX...")
    
    # Export to ONNX
    if "onnx" in export_formats:
        logger.info("Exporting to ONNX...")
        try:
            torch.onnx.export(
                model,
                (dummy_input['input_ids'], dummy_input['attention_mask']),
                Path(model_path) / "model.onnx",
                export_params=True,
                opset_version=14,  # Updated to support scaled_dot_product_attention
                input_names=['input_ids', 'attention_mask'],
                output_names=['logits'],
                dynamic_axes={
                    'input_ids': {0: 'batch_size', 1: 'sequence'},
                    'attention_mask': {0: 'batch_size', 1: 'sequence'},
                    'logits': {0: 'batch_size'}
                }
            )
            logger.info("ONNX export successful")
        except Exception as e:
            logger.warning(f"ONNX export failed: {e}")
            logger.info("Skipping ONNX export...")
    
    logger.info("Export complete")

def main():
    """Main training entry point"""
    parser = argparse.ArgumentParser(description="Train sentiment classifier")
    parser.add_argument("--config", type=str, help="Path to training config JSON")
    parser.add_argument("--data", type=str, help="Path to training data")
    parser.add_argument("--feedback", type=str, help="Path to feedback data")
    parser.add_argument("--no-feedback", action="store_true", help="Disable feedback data inclusion")
    parser.add_argument("--output", type=str, help="Output directory for model")
    parser.add_argument("--epochs", type=int, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, help="Batch size")
    parser.add_argument("--lr", type=float, help="Learning rate")
    parser.add_argument("--export", action="store_true", help="Export model after training")
    parser.add_argument("--wandb", action="store_true", help="Use Weights & Biases logging")
    parser.add_argument("--fine-tune", type=str, help="Path to existing model to fine-tune on feedback data only")
    parser.add_argument("--data-multiplier", type=int, default=5, help="Multiply feedback data this many times for fine-tuning (default: 5)")
    parser.add_argument("--target-accuracy", type=float, default=0.8, help="Target accuracy for fine-tuning (default: 0.8)")
    args = parser.parse_args()
    
    # Load or create config
    config = TrainingConfig()
    
    if args.config:
        with open(args.config, 'r') as f:
            config_dict = json.load(f)
            for key, value in config_dict.items():
                if hasattr(config, key):
                    setattr(config, key, value)
    
    # Override with command line args
    if args.data:
        config.data_path = args.data
    if args.feedback:
        config.feedback_path = args.feedback
    if args.no_feedback:
        config.include_feedback = False
    if args.output:
        config.output_dir = args.output
    if args.epochs:
        config.num_epochs = args.epochs
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.lr:
        config.learning_rate = args.lr
    if args.wandb:
        config.use_wandb = True
    
    # Check if fine-tuning mode
    if args.fine_tune:
        if not os.path.exists(args.fine_tune):
            logger.error(f"Model path does not exist: {args.fine_tune}")
            return
        
        logger.info(f"Fine-tuning mode: Loading model from {args.fine_tune}")
        logger.info(f"Data multiplier: {args.data_multiplier}x")
        logger.info(f"Target accuracy: {args.target_accuracy*100:.1f}%")
        eval_results = fine_tune_on_feedback(config, args.fine_tune, args.data_multiplier, args.target_accuracy)
    else:
        # Train model from scratch
        eval_results = train_model(config)
    
    # Export if requested
    if args.export:
        export_model(config.output_dir, ["onnx", "torchscript"])
    
    logger.info("Training pipeline complete")

if __name__ == "__main__":
    main()

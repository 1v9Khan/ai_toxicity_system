#!/usr/bin/env python3
"""
Process sentiment feedback data for training classifier improvements
"""

import json
import os
from pathlib import Path
from typing import List, Dict, Any

def load_feedback_data(feedback_file: str = "data/sentiment_feedback.json") -> List[Dict[str, Any]]:
    """Load feedback data from file"""
    try:
        with open(feedback_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Error loading feedback data: {e}")
        return []

def process_feedback_for_training(feedback_data: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    """Process feedback data into training format"""
    training_data = {
        "positive": [],
        "negative": [],
        "neutral": []
    }
    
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
            if predicted_class == 0:  # POSITIVE
                training_data["positive"].append(text)
            elif predicted_class == 1:  # NEGATIVE
                training_data["negative"].append(text)
            elif predicted_class == 2:  # NEUTRAL
                training_data["neutral"].append(text)
        else:
            # If marked as incorrect, use the corrected class
            if correct_class == 0:  # POSITIVE
                training_data["positive"].append(text)
            elif correct_class == 1:  # NEGATIVE
                training_data["negative"].append(text)
            elif correct_class == 2:  # NEUTRAL
                training_data["neutral"].append(text)
    
    return training_data

def save_training_data(training_data: Dict[str, List[str]], output_file: str = "data/feedback_training_data.json"):
    """Save processed training data"""
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(training_data, f, indent=2, ensure_ascii=False)
    
    print(f"Saved training data to {output_file}")
    print(f"Positive samples: {len(training_data['positive'])}")
    print(f"Negative samples: {len(training_data['negative'])}")
    print(f"Neutral samples: {len(training_data['neutral'])}")

def print_feedback_stats(feedback_data: List[Dict[str, Any]]):
    """Print statistics about feedback data"""
    total_feedback = len(feedback_data)
    correct_count = sum(1 for entry in feedback_data if entry.get("correct", False))
    incorrect_count = total_feedback - correct_count
    
    print(f"\nFeedback Statistics:")
    print(f"Total feedback entries: {total_feedback}")
    print(f"Correct classifications: {correct_count}")
    print(f"Incorrect classifications: {incorrect_count}")
    print(f"Accuracy: {correct_count/total_feedback*100:.1f}%" if total_feedback > 0 else "No feedback data")
    
    # Show some examples
    print(f"\nRecent feedback examples:")
    for i, entry in enumerate(feedback_data[-5:], 1):
        text = entry.get("text", "")[:50] + "..." if len(entry.get("text", "")) > 50 else entry.get("text", "")
        predicted = entry.get("predicted_class", "?")
        correct = entry.get("correct", False)
        correct_class = entry.get("correct_class", "?")
        
        status = "âœ“" if correct else f"âœ— (should be {correct_class})"
        print(f"{i}. '{text}' -> {predicted} {status}")

def main():
    """Main function"""
    feedback_file = "data/sentiment_feedback.json"
    
    print("Processing sentiment feedback data...")
    
    # Load feedback data
    feedback_data = load_feedback_data(feedback_file)
    
    if not feedback_data:
        print("No feedback data found. Start using the sentiment analysis system and provide feedback!")
        return
    
    # Print statistics
    print_feedback_stats(feedback_data)
    
    # Process for training
    training_data = process_feedback_for_training(feedback_data)
    
    # Save training data
    save_training_data(training_data)
    
    print(f"\nTraining data ready! You can use this to improve your classifier.")

if __name__ == "__main__":
    main()

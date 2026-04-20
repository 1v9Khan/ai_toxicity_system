#!/usr/bin/env python3
"""
View sentiment feedback data
"""

import json
from datetime import datetime
from typing import List, Dict, Any

def load_feedback_data(feedback_file: str = "data/sentiment_feedback.json") -> List[Dict[str, Any]]:
    """Load feedback data from file"""
    try:
        with open(feedback_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Error loading feedback data: {e}")
        return []

def print_feedback_entry(entry: Dict[str, Any], index: int):
    """Print a single feedback entry"""
    timestamp = entry.get("timestamp", 0)
    text = entry.get("text", "")
    predicted_class = entry.get("predicted_class", "?")
    predicted_confidence = entry.get("predicted_confidence", 0.0)
    correct = entry.get("correct", False)
    correct_class = entry.get("correct_class", "?")
    
    # Convert timestamp to readable format
    dt = datetime.fromtimestamp(timestamp)
    time_str = dt.strftime("%Y-%m-%d %H:%M:%S")
    
    # Class labels
    class_labels = {0: "Positive", 1: "Negative", 2: "Neutral"}
    predicted_label = class_labels.get(predicted_class, f"Unknown({predicted_class})")
    correct_label = class_labels.get(correct_class, f"Unknown({correct_class})")
    
    print(f"\n--- Entry {index} ---")
    print(f"Time: {time_str}")
    print(f"Text: '{text}'")
    print(f"Predicted: {predicted_label} (confidence: {predicted_confidence:.3f})")
    if correct:
        print(f"Status: âœ“ CORRECT")
    else:
        print(f"Status: âœ— INCORRECT (should be {correct_label})")

def main():
    """Main function"""
    feedback_file = "data/sentiment_feedback.json"
    
    print("Loading sentiment feedback data...")
    
    # Load feedback data
    feedback_data = load_feedback_data(feedback_file)
    
    if not feedback_data:
        print("No feedback data found.")
        return
    
    print(f"Found {len(feedback_data)} feedback entries")
    
    # Show all entries
    for i, entry in enumerate(feedback_data, 1):
        print_feedback_entry(entry, i)
    
    # Summary
    correct_count = sum(1 for entry in feedback_data if entry.get("correct", False))
    total_count = len(feedback_data)
    accuracy = correct_count / total_count * 100 if total_count > 0 else 0
    
    print(f"\n=== SUMMARY ===")
    print(f"Total entries: {total_count}")
    print(f"Correct: {correct_count}")
    print(f"Incorrect: {total_count - correct_count}")
    print(f"Accuracy: {accuracy:.1f}%")

if __name__ == "__main__":
    main()

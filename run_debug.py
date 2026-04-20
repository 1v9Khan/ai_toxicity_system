#!/usr/bin/env python3
"""
Debug GUI Launcher
Runs the main sentiment analysis system with debug GUI
"""

import sys
import threading
import time
from pathlib import Path

# Add current directory to path
sys.path.append(str(Path(__file__).parent))

from main import SentimentAnalyzer, Config
from debug_gui import DebugGUI
import logging

def main():
    """Run the sentiment analyzer with debug GUI"""
    print("ðŸš€ Starting Sentiment Analysis with Debug GUI...")
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    try:
        # Load configuration
        config = Config()
        
        # Create sentiment analyzer
        analyzer = SentimentAnalyzer(config)
        
        # Create debug GUI
        debug_gui = DebugGUI()
        
        # Set the debug GUI in the analyzer
        analyzer.debug_gui = debug_gui
        
        # Start the analyzer in a separate thread
        analyzer_thread = threading.Thread(target=analyzer.start, daemon=True)
        analyzer_thread.start()
        
        print("âœ… Sentiment analyzer started in background")
        print("âœ… Debug GUI opened")
        print("ðŸŽ® Ready for gaming toxicity detection!")
        print("\nðŸ“‹ Training Mode Instructions:")
        print("1. Check 'Training Mode' to enable corrections")
        print("2. Mark transcriptions as correct/incorrect")
        print("3. Provide corrections for wrong transcriptions")
        print("4. Save training data when done")
        print("\nPress Ctrl+C to stop...")
        
        # Run the GUI (this blocks until GUI is closed)
        debug_gui.run()
        
    except KeyboardInterrupt:
        print("\nðŸ›‘ Shutting down...")
    except Exception as e:
        print(f"âŒ Error: {e}")
        logging.exception("Error in main")
    finally:
        # Cleanup
        try:
            if 'analyzer' in locals():
                analyzer.stop()
            if 'debug_gui' in locals():
                debug_gui.cleanup()
        except:
            pass
        
        print("ðŸ‘‹ Goodbye!")

if __name__ == "__main__":
    main()

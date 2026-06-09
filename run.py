#!/usr/bin/env python3
"""
Convenience script to run the Fundraising Intelligence Platform.

Usage:
    python run.py          # Trains model then launches dashboard
    python run.py --train  # Only train the model
"""

import subprocess
import sys
from pathlib import Path


def main():
    """Run the main application workflow."""
    print("🐾 Fundraising Intelligence Platform for Animal Advocacy")
    print("=" * 55)
    
    if "--train" in sys.argv or not Path("models/catboost_donor_prediction.joblib").exists():
        print("\nTraining model...")
        subprocess.run([sys.executable, "-m", "src.train_model"], check=True)
        print("✅ Model training complete.\n")
    
    print("Launching dashboard...")
    print("The app will open in your browser shortly.")
    subprocess.run([sys.executable, "-m", "streamlit", "run", "dashboard/app.py"])


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Dashboard stopped by user.")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        sys.exit(1)

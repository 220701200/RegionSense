import os
import shutil
import json
from pathlib import Path

def setup_kaggle_key():
    print("RegionSense Kaggle Setup")
    print("------------------------")
    
    # 1. Check for .kaggle directory
    home = Path.home()
    kaggle_dir = home / ".kaggle"
    kaggle_dir.mkdir(exist_ok=True)
    
    print(f"Kaggle config directory: {kaggle_dir}")
    
    # 2. Ask user for key location or content
    print("\nIf you have your 'kaggle.json' file, please paste its full path below.")
    print("Alternatively, if you haven't downloaded it yet, go to https://www.kaggle.com/me/account and create a new API token.")
    
    key_path_input = input("Enter path to kaggle.json (or press Enter if you manually placed it): ").strip()
    
    if key_path_input:
        key_path = Path(key_path_input)
        if key_path.exists():
            dest = kaggle_dir / "kaggle.json"
            shutil.copy2(key_path, dest)
            print(f"Success! Copied to {dest}")
        else:
            print("File not found. Please check the path.")
    else:
        # Check if it exists now
        if (kaggle_dir / "kaggle.json").exists():
            print("kaggle.json found in directory. You are good to go!")
        else:
            print("kaggle.json not found. Please manually place it in the directory above.")

if __name__ == "__main__":
    setup_kaggle_key()

from datasets import load_dataset
import os

# List of languages you requested
langs = {
    "or": "20231101.or", 
    # "hi": "20231101.hi", 
    "kn": "20231101.kn", 
    "tulu": "20231101.tcy"
}

for lang_code, config in langs.items():
    print(f"Downloading {lang_code}...")
    
    # Load the dataset
    ds = load_dataset("wikimedia/wikipedia", config, split='train')
    
    # Save it to a local folder as a JSON file
    filename = f"wikipedia_{lang_code}.jsonl"
    ds.to_json(filename)
    
    print(f"Saved {lang_code} to {os.path.abspath(filename)}")
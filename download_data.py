"""
Download datasets for training
Supports: TinyStories, WikiText-2
"""
import os
import urllib.request
import zipfile
import tarfile
from pathlib import Path


def download_file(url, dest_path):
    """Download a file with progress"""
    print(f"Downloading {url}...")
    urllib.request.urlretrieve(url, dest_path)
    print(f"Downloaded to {dest_path}")


def download_tinystories():
    """Download TinyStories dataset"""
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    # TinyStories dataset URL (using a publicly available version)
    # Note: This is a placeholder - you may need to find the actual URL
    url = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories_all_data.tar.gz"
    
    tar_path = data_dir / "TinyStories.tar.gz"
    txt_path = data_dir / "tinystories.txt"
    
    if txt_path.exists():
        print(f"TinyStories already exists at {txt_path}")
        return str(txt_path)
    
    try:
        print("Downloading TinyStories dataset...")
        download_file(url, tar_path)
        
        # Extract
        print("Extracting...")
        with tarfile.open(tar_path, 'r:gz') as tar:
            tar.extractall(data_dir)
        
        # Combine all text files into one
        print("Combining text files...")
        with open(txt_path, 'w', encoding='utf-8') as outfile:
            for file_path in data_dir.glob("*.txt"):
                if file_path.name != "tinystories.txt":
                    with open(file_path, 'r', encoding='utf-8') as infile:
                        outfile.write(infile.read())
        
        print(f"Dataset ready at {txt_path}")
        return str(txt_path)
    except Exception as e:
        print(f"Error downloading TinyStories: {e}")
        print("Falling back to WikiText-2...")
        return download_wikitext2()


def download_wikitext2():
    """Download WikiText-2 dataset (smaller, faster)"""
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    # WikiText-2 from HuggingFace (updated URL)
    # Try multiple sources
    urls = [
        "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt",
        "https://huggingface.co/datasets/wikitext/resolve/main/wikitext-2-raw-v1.zip",
    ]
    
    txt_path = data_dir / "wikitext2.txt"
    
    if txt_path.exists():
        print(f"WikiText-2 already exists at {txt_path}")
        return str(txt_path)
    
    # Try direct download of train.txt
    try:
        print("Downloading WikiText-2 dataset (direct)...")
        import urllib.request
        url = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt"
        urllib.request.urlretrieve(url, txt_path)
        print(f"Dataset ready at {txt_path}")
        return str(txt_path)
    except Exception as e1:
        print(f"Direct download failed: {e1}")
        # Try alternative: download from HuggingFace
        try:
            zip_path = data_dir / "wikitext-2.zip"
            url = "https://huggingface.co/datasets/wikitext/resolve/main/wikitext-2-raw-v1.zip"
            print("Trying HuggingFace download...")
            download_file(url, zip_path)
            
            # Extract
            print("Extracting...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(data_dir)
            
            # Find and combine train files
            print("Combining text files...")
            with open(txt_path, 'w', encoding='utf-8') as outfile:
                # Look for train files in extracted directory
                for train_file in data_dir.rglob("wiki.train.raw"):
                    with open(train_file, 'r', encoding='utf-8') as infile:
                        outfile.write(infile.read())
                    break
            
            print(f"Dataset ready at {txt_path}")
            return str(txt_path)
        except Exception as e2:
            print(f"Error downloading WikiText-2: {e2}")
            print("Will use synthetic data instead.")
            return None


def download_simple_text():
    """Download a simple text file for quick testing"""
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    # Use a simple public domain text (Project Gutenberg)
    url = "https://www.gutenberg.org/files/1342/1342-0.txt"  # Pride and Prejudice
    
    txt_path = data_dir / "simple_text.txt"
    
    if txt_path.exists():
        print(f"Text file already exists at {txt_path}")
        return str(txt_path)
    
    try:
        print("Downloading sample text...")
        download_file(url, txt_path)
        print(f"Dataset ready at {txt_path}")
        return str(txt_path)
    except Exception as e:
        print(f"Error downloading text: {e}")
        return None


if __name__ == "__main__":
    import sys
    
    dataset = sys.argv[1] if len(sys.argv) > 1 else "wikitext"
    
    if dataset == "tinystories":
        download_tinystories()
    elif dataset == "wikitext" or dataset == "wikitext2":
        download_wikitext2()
    elif dataset == "simple":
        download_simple_text()
    else:
        print("Available datasets: tinystories, wikitext, simple")
        print("Usage: python download_data.py [dataset_name]")


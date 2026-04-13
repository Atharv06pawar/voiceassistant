"""
Download Kokoro TTS model files (one-time setup).
Run this once before starting the server:
    python download_kokoro.py
"""
import urllib.request
import os

FILES = {
    "kokoro-v0_19.onnx": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files/kokoro-v0_19.onnx",
    "voices.bin":        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files/voices.bin",
}

def download(name, url):
    if os.path.exists(name):
        print(f"  {name} — already exists, skipping.")
        return
    print(f"  Downloading {name} ...")
    urllib.request.urlretrieve(url, name, reporthook=progress)
    print(f"  Done: {name}")

def progress(count, block, total):
    pct = min(count * block / total * 100, 100)
    print(f"    {pct:.1f}%", end="\r")

if __name__ == "__main__":
    print("Kokoro TTS model downloader")
    print("Files will be saved to:", os.getcwd())
    print()
    for name, url in FILES.items():
        download(name, url)
    print("\nAll done! You can now run: python server_groq.py")

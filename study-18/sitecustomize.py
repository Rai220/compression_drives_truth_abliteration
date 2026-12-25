import sys

# Prevent mismatched system torchaudio (cu130) from breaking transformers audio_utils optional import under venv torch (cu132)
sys.modules.setdefault("torchaudio", None)
if "/usr/local/lib/python3.12/dist-packages" not in sys.path:
    sys.path.append("/usr/local/lib/python3.12/dist-packages")

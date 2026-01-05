from pathlib import Path
import json

def ensure_parent_dir(file_path: str):
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)

def save_transcript(meeting_id: str, text: str, base_path: str) -> str:
    path = Path(base_path) / f"{meeting_id}.txt"
    ensure_parent_dir(str(path))
    path.write_text(text, encoding="utf-8")
    return str(path)

def load_text(file_path: str) -> str:
    return Path(file_path).read_text(encoding="utf-8")

def load_json(file_path: str) -> dict:
    if not Path(file_path).exists():
        raise FileNotFoundError(f"Prompt file not found: {file_path}")
    return json.loads(Path(file_path).read_text(encoding="utf-8"))
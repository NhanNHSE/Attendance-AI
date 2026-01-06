import json
from pathlib import Path
from datetime import datetime
from typing import Any, Dict

def save_response(*,task: str, meeting_id: str, response: Dict[str, Any], base_dir: str = "data/logs/llm") -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    out_dir = Path(base_dir) / task
    out_dir.mkdir(parents=True, exist_ok=True)

    path = out_dir / f"{meeting_id}_{ts}.json"
    path.write_text(
        json.dumps(response, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    return str(path)
import urllib.parse
from typing import Optional

def get_object_from_url(url: str) -> Optional[str]:
    try:
        path = urllib.parse.urlparse(url).path
        parts = path.lstrip('/').split('/', 1)
        if len(parts) > 1:
            return parts[1]
        return None
    except Exception:
        return None
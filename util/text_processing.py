from unidecode import unidecode

def normalize_search_string(search_str: str) -> str:
    if not search_str:
        return ""
    return unidecode(search_str).lower()
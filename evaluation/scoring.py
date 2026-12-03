"""Shared evaluation scoring and UTF-8 result storage."""
import json
from pathlib import Path
from f1.grounding import score

def save(path,value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf8")

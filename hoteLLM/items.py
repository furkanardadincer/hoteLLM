# @'
from dataclasses import dataclass
from typing import Optional, Dict

@dataclass
class HotelItem:
    hotel_name: str
    province: Optional[str]
    district: Optional[str]
    certificate_type: str
    source_url: str
    last_seen: str   # ISO datetime
    extras: Dict[str, str]
# '@ | Set-Content -Encoding UTF8 .\hoteLLM\items.py

from dataclasses import dataclass, asdict
from typing import Any


@dataclass
class SystemEvent:
    event_id: str
    event_type: str
    timestamp: str
    source_module: str
    data: dict[str, Any]

    def to_dict(self):
        return asdict(self)

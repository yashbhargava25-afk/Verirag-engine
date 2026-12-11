"""Structured JSON Lines audit logger for security and governance events."""

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


class AuditLogger:
    """Thread-safe append-only JSONL writer for upload, query, and security events."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def log_event(
        self,
        event_type: str,
        *,
        status: str = "success",
        user_id: Optional[str] = None,
        role: Optional[str] = None,
        workspace: Optional[str] = None,
        client_ip: Optional[str] = None,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        """Append a single structured audit record to `logs/audit.jsonl`."""
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            "status": status,
            "user_id": user_id or "anonymous",
            "role": role or "none",
            "workspace": workspace,
            "client_ip": client_ip,
            "details": details or {},
        }
        line = json.dumps(record, default=str)
        try:
            with self._lock:
                with self.log_path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
        except Exception:
            logger.exception("Failed to write audit event '%s'", event_type)

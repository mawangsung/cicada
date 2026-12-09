"""odin.server.worklog — 작업 위치(provenance) 기록기.

어디서 작업했는지를 세션 단위 환경 지문(fingerprint)으로 남기고,
각 작업(action)이 어디서(target: repo / drive / bigquery / mistral ...) 일어났는지
JSONL로 追記한다. RVN 증거 discipline(SHA256 기록)과 같은 맥락.

표준 라이브러리만 사용한다 (numpy 불필요).
"""
from __future__ import annotations

import getpass
import json
import os
import socket
from datetime import datetime, timezone
from pathlib import Path


def _read_text(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return None


def environment_fingerprint() -> dict:
    """현재 실행 환경의 지문을 수집한다 (다른 대화/세션과 동일성 비교용)."""
    namespaces: dict[str, str] = {}
    ns_dir = Path("/proc/self/ns")
    if ns_dir.is_dir():
        for p in sorted(ns_dir.iterdir()):
            try:
                namespaces[p.name] = os.readlink(p)
            except OSError:
                continue
    return {
        "hostname": socket.gethostname(),
        "boot_id": _read_text("/proc/sys/kernel/random/boot_id"),
        "user": getpass.getuser(),
        "uid": os.getuid(),
        "cwd": os.getcwd(),
        "pid1": _read_text("/proc/1/comm"),
        "namespaces": namespaces,
        "captured_at": datetime.now(timezone.utc).isoformat(),
    }


def session_key(fp: dict) -> str:
    """환경 지문에서 세션 식별키를 만든다 (hostname + boot_id)."""
    return f"{fp.get('hostname')}@{fp.get('boot_id')}"


class Worklog:
    """JSONL 기반 작업 위치 로그.

    사용 예:
        wl = Worklog("worklog.jsonl")
        wl.record("audit", "google_drive", {"files": 64})
        wl.record("pr_open", "github:mawangsung/cicada", {"pr": 5})
    """

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        self.session = environment_fingerprint()

    def record(self, action: str, target: str, detail: dict | None = None) -> dict:
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "session": session_key(self.session),
            "session_full": self.session,
            "action": action,
            "target": target,
            "detail": detail or {},
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def read_all(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                out.append(json.loads(line))
        return out


if __name__ == "__main__":
    import sys

    log = Worklog(sys.argv[1] if len(sys.argv) > 1 else "worklog.jsonl")
    print(json.dumps(log.session, ensure_ascii=False, indent=2))

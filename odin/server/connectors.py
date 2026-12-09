"""odin.server.connectors — Mistral 서버형 커넥터 매니페스트.

"Mistral 붙이기": 이 서버(에이전트)가 서버형으로 동작하기 위해 필요한
Mistral MCP 커넥터와 그 역할을 선언한다. 실제 연결(인증)은 Mistral Studio에서
수행되고, 여기 코드는 list_my_connectors 결과와 대조해 부착 여부만 검증한다.

필수 커넥터 (이 세션에서 확인된 것):
  - github_app        : GitHub repo/PR/issue (gh CLI와 병행)
  - google_drive_mcp  : Google Drive 검색/읽기/다운로드
  - bigquery_         : BigQuery 읽기 (쿼리 실행은 본인 GCP project ID 필요)
"""
from __future__ import annotations

REQUIRED_CONNECTORS: dict[str, dict] = {
    "github_app": {
        "purpose": "GitHub 저장소/PR/이슈 읽기·쓰기",
        "auth": "oauth2",
        "verified_session": "2026-11-20 sandbox",
    },
    "google_drive_mcp": {
        "purpose": "Google Drive 파일 검색/읽기/다운로드",
        "auth": "oauth2",
        "verified_session": "2026-11-20 sandbox",
    },
    "bigquery_": {
        "purpose": "BigQuery 데이터셋 조회/읽기 쿼리 (project ID 필요)",
        "auth": "oauth2",
        "verified_session": "2026-11-20 sandbox (project ID 미확인)",
    },
}


def required_names() -> list[str]:
    return list(REQUIRED_CONNECTORS)


def check(connected_names: list[str]) -> dict[str, bool]:
    """현재 연결된 커넥터 이름 목록에서 필수 커넥터 부착 여부를 반환한다."""
    return {name: name in connected_names for name in REQUIRED_CONNECTORS}


def missing(connected_names: list[str]) -> list[str]:
    return [name for name, ok in check(connected_names).items() if not ok]

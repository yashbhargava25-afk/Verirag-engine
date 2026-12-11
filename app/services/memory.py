"""Thread-safe session memory service scoped by user and workspace."""

import asyncio
from collections import defaultdict, deque

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from app.models.schemas import ChatTurn


class SessionMemoryService:
    """Maintains bounded conversation history per (user_id, workspace, session_id)."""

    def __init__(self, max_turns: int = 10) -> None:
        self.max_turns = max_turns
        self._sessions: dict[str, deque[BaseMessage]] = defaultdict(
            lambda: deque(maxlen=max_turns * 2)
        )
        self._lock = asyncio.Lock()

    @staticmethod
    def _key(user_id: str, workspace: str, session_id: str) -> str:
        return f"{user_id}::{workspace}::{session_id}"

    async def get_history(
        self, user_id: str, workspace: str, session_id: str
    ) -> list[BaseMessage]:
        """Return a snapshot list of LangChain messages for the session."""
        key = self._key(user_id, workspace, session_id)
        async with self._lock:
            return list(self._sessions.get(key, []))

    async def append_turn(
        self,
        user_id: str,
        workspace: str,
        session_id: str,
        question: str,
        answer: str,
    ) -> None:
        """Append a completed user/AI exchange to the session history."""
        key = self._key(user_id, workspace, session_id)
        async with self._lock:
            history = self._sessions[key]
            history.append(HumanMessage(content=question))
            history.append(AIMessage(content=answer))

    async def get_turns(
        self, user_id: str, workspace: str, session_id: str
    ) -> list[ChatTurn]:
        """Return serialized ChatTurn items for inspection endpoints."""
        messages = await self.get_history(user_id, workspace, session_id)
        turns: list[ChatTurn] = []
        for msg in messages:
            role = "human" if isinstance(msg, HumanMessage) else "ai"
            turns.append(ChatTurn(role=role, content=str(msg.content)))
        return turns

    async def clear_session(self, user_id: str, workspace: str, session_id: str) -> bool:
        """Delete a session's history; return True if it existed."""
        key = self._key(user_id, workspace, session_id)
        async with self._lock:
            return self._sessions.pop(key, None) is not None

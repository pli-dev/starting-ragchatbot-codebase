"""Shared fixtures for the backend test suite."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from config import Config
from models import Course, CourseChunk, Lesson
from vector_store import SearchResults, VectorStore

COURSE_TITLE = "Building Towards Computer Use with Anthropic"
COURSE_LINK = "https://example.com/course"


# --------------------------------------------------------------------------- #
# Sample data
# --------------------------------------------------------------------------- #
@pytest.fixture
def sample_course() -> Course:
    return Course(
        title=COURSE_TITLE,
        course_link=COURSE_LINK,
        instructor="Test Instructor",
        lessons=[
            Lesson(
                lesson_number=0,
                title="Introduction",
                lesson_link="https://example.com/l0",
            ),
            Lesson(
                lesson_number=1,
                title="Tool Use Basics",
                lesson_link="https://example.com/l1",
            ),
        ],
    )


@pytest.fixture
def sample_chunks() -> list[CourseChunk]:
    return [
        CourseChunk(
            content="Lesson 0 content: Welcome to the course. We introduce computer use and agents.",
            course_title=COURSE_TITLE,
            lesson_number=0,
            chunk_index=0,
        ),
        CourseChunk(
            content="Lesson 1 content: Tool use lets Claude call functions you define with a JSON schema.",
            course_title=COURSE_TITLE,
            lesson_number=1,
            chunk_index=1,
        ),
        CourseChunk(
            content="The model returns a tool_use block and your code returns a tool_result block.",
            course_title=COURSE_TITLE,
            lesson_number=1,
            chunk_index=2,
        ),
    ]


# --------------------------------------------------------------------------- #
# Vector stores
# --------------------------------------------------------------------------- #
@pytest.fixture
def make_vector_store(tmp_path, sample_course, sample_chunks):
    """Factory: real VectorStore on a temp Chroma dir, loaded with the sample course."""

    def _make(max_results: int) -> VectorStore:
        store = VectorStore(
            str(tmp_path / f"chroma_{max_results}"), Config.EMBEDDING_MODEL, max_results
        )
        store.add_course_metadata(sample_course)
        store.add_course_content(sample_chunks)
        return store

    return _make


@pytest.fixture
def mock_vector_store():
    store = MagicMock(spec=VectorStore)
    store.search.return_value = SearchResults(documents=[], metadata=[], distances=[])
    store.get_lesson_link.return_value = None
    store.get_course_link.return_value = COURSE_LINK
    return store


@pytest.fixture
def test_config(tmp_path):
    """A Config copy pointing at a temp Chroma dir, MAX_RESULTS defaulting to a sane 5."""
    return SimpleNamespace(
        ANTHROPIC_API_KEY="test-key",
        ANTHROPIC_MODEL=Config.ANTHROPIC_MODEL,
        EMBEDDING_MODEL=Config.EMBEDDING_MODEL,
        CHUNK_SIZE=Config.CHUNK_SIZE,
        CHUNK_OVERLAP=Config.CHUNK_OVERLAP,
        MAX_RESULTS=5,
        MAX_HISTORY=Config.MAX_HISTORY,
        CHROMA_PATH=str(tmp_path / "rag_chroma"),
    )


# --------------------------------------------------------------------------- #
# Fake Anthropic responses
# --------------------------------------------------------------------------- #
def text_block(text: str):
    return SimpleNamespace(type="text", text=text)


def tool_use_block(name: str, input: dict, id: str = "toolu_1"):
    return SimpleNamespace(type="tool_use", name=name, input=input, id=id)


def make_response(content: list, stop_reason: str = "end_turn"):
    return SimpleNamespace(content=content, stop_reason=stop_reason)


# --------------------------------------------------------------------------- #
# API testing
#
# backend/app.py can't be imported in tests: it builds a real RAGSystem and
# mounts ../frontend as static files at import time. So we build a small app
# here that mirrors app.py's endpoints and schemas, wired to a mock RAGSystem.
# --------------------------------------------------------------------------- #
@pytest.fixture
def mock_rag_system():
    rag = MagicMock()
    rag.session_manager.create_session.return_value = "session_1"
    rag.query.return_value = (
        "Tool use lets Claude call your functions.",
        [
            {
                "text": f"{COURSE_TITLE} - Lesson 1",
                "link": "https://example.com/l1",
                "course_title": COURSE_TITLE,
                "lesson_number": 1,
            }
        ],
    )
    rag.get_course_analytics.return_value = {
        "total_courses": 1,
        "course_titles": [COURSE_TITLE],
    }
    return rag


@pytest.fixture
def api_app(mock_rag_system):
    from typing import List, Optional

    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse
    from pydantic import BaseModel

    class QueryRequest(BaseModel):
        query: str
        session_id: Optional[str] = None

    class Source(BaseModel):
        text: str
        link: Optional[str] = None
        course_title: Optional[str] = None
        lesson_number: Optional[int] = None

    class QueryResponse(BaseModel):
        answer: str
        sources: List[Source]
        session_id: str

    class CourseStats(BaseModel):
        total_courses: int
        course_titles: List[str]

    app = FastAPI()
    rag = mock_rag_system

    @app.post("/api/query", response_model=QueryResponse)
    async def query_documents(request: QueryRequest):
        try:
            session_id = request.session_id or rag.session_manager.create_session()
            answer, sources = rag.query(request.query, session_id)
            return QueryResponse(answer=answer, sources=sources, session_id=session_id)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/courses", response_model=CourseStats)
    async def get_course_stats():
        try:
            analytics = rag.get_course_analytics()
            return CourseStats(
                total_courses=analytics["total_courses"],
                course_titles=analytics["course_titles"],
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.delete("/api/session/{session_id}")
    async def delete_session(session_id: str):
        rag.session_manager.delete_session(session_id)
        return {"status": "ok"}

    @app.get("/", response_class=HTMLResponse)
    async def root():
        return "<html><body>RAG Chatbot</body></html>"

    return app


@pytest.fixture
def client(api_app):
    from fastapi.testclient import TestClient

    return TestClient(api_app)

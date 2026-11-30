"""API endpoint tests against the test app built in conftest.py (RAGSystem mocked)."""

from conftest import COURSE_TITLE


class TestQueryEndpoint:
    def test_returns_answer_sources_and_session(self, client):
        r = client.post("/api/query", json={"query": "What is tool use?"})
        assert r.status_code == 200
        body = r.json()
        assert body["answer"] == "Tool use lets Claude call your functions."
        assert body["session_id"] == "session_1"
        assert body["sources"][0]["course_title"] == COURSE_TITLE
        assert body["sources"][0]["lesson_number"] == 1

    def test_creates_session_when_missing(self, client, mock_rag_system):
        client.post("/api/query", json={"query": "hi"})
        mock_rag_system.session_manager.create_session.assert_called_once()
        mock_rag_system.query.assert_called_once_with("hi", "session_1")

    def test_reuses_provided_session(self, client, mock_rag_system):
        r = client.post("/api/query", json={"query": "hi", "session_id": "abc"})
        assert r.json()["session_id"] == "abc"
        mock_rag_system.session_manager.create_session.assert_not_called()
        mock_rag_system.query.assert_called_once_with("hi", "abc")

    def test_sources_with_optional_fields_omitted(self, client, mock_rag_system):
        mock_rag_system.query.return_value = ("ans", [{"text": "only text"}])
        body = client.post("/api/query", json={"query": "q"}).json()
        assert body["sources"] == [
            {
                "text": "only text",
                "link": None,
                "course_title": None,
                "lesson_number": None,
            }
        ]

    def test_empty_sources(self, client, mock_rag_system):
        mock_rag_system.query.return_value = ("general answer", [])
        assert client.post("/api/query", json={"query": "q"}).json()["sources"] == []

    def test_missing_query_is_422(self, client):
        assert client.post("/api/query", json={}).status_code == 422

    def test_wrong_type_is_422(self, client):
        assert client.post("/api/query", json={"query": 123}).status_code == 422

    def test_invalid_json_is_422(self, client):
        r = client.post(
            "/api/query",
            content="not json",
            headers={"Content-Type": "application/json"},
        )
        assert r.status_code == 422

    def test_get_not_allowed(self, client):
        assert client.get("/api/query").status_code == 405

    def test_rag_failure_is_500_with_detail(self, client, mock_rag_system):
        mock_rag_system.query.side_effect = RuntimeError("anthropic down")
        r = client.post("/api/query", json={"query": "q"})
        assert r.status_code == 500
        assert r.json()["detail"] == "anthropic down"


class TestCoursesEndpoint:
    def test_returns_stats(self, client):
        r = client.get("/api/courses")
        assert r.status_code == 200
        assert r.json() == {"total_courses": 1, "course_titles": [COURSE_TITLE]}

    def test_no_courses(self, client, mock_rag_system):
        mock_rag_system.get_course_analytics.return_value = {
            "total_courses": 0,
            "course_titles": [],
        }
        assert client.get("/api/courses").json() == {
            "total_courses": 0,
            "course_titles": [],
        }

    def test_failure_is_500(self, client, mock_rag_system):
        mock_rag_system.get_course_analytics.side_effect = RuntimeError("chroma error")
        r = client.get("/api/courses")
        assert r.status_code == 500
        assert r.json()["detail"] == "chroma error"

    def test_post_not_allowed(self, client):
        assert client.post("/api/courses").status_code == 405


class TestSessionEndpoint:
    def test_delete_session(self, client, mock_rag_system):
        r = client.delete("/api/session/abc")
        assert r.status_code == 200
        assert r.json() == {"status": "ok"}
        mock_rag_system.session_manager.delete_session.assert_called_once_with("abc")


class TestRootEndpoint:
    def test_serves_html(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/html")
        assert "RAG Chatbot" in r.text

    def test_unknown_route_404(self, client):
        assert client.get("/api/nope").status_code == 404

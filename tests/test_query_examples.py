"""Formato de scripts/query_examples.py (sin red)."""

from scripts import query_examples


def test_five_queries_cover_the_five_angles():
    labels = [label for label, _ in query_examples.QUERIES]

    assert len(labels) == 5
    assert any("Dominio distinto" in label for label in labels)


def test_format_shows_distance_type_trace_and_component():
    content = "[Project: X]\n[Client sector: finance]\n\nComponent: OAuth backend\nDescription: ..."
    data = {
        "k": 5,
        "search_time_ms": 120,
        "results": [
            {
                "chunk_id": 7,
                "distance": 0.123456,
                "chunk_type": "budget_component",
                "metadata": {"chunk_id": "BUD-1::AUTH-1"},
                "content": content,
            }
        ],
    }

    out = query_examples.format_results("Match directo", "jwt auth", data)

    assert "distance=0.1235" in out
    assert "BUD-1::AUTH-1  → OAuth backend" in out
    assert "[Project: X] [Client sector: finance]" in out


def test_empty_results_are_explained():
    out = query_examples.format_results(
        "x", "q", {"k": 5, "search_time_ms": 1, "results": []}
    )

    assert "corpus está vacío" in out

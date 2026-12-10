"""Helpers de los scripts del vivo de la Sesión 8 (sin red ni base)."""

import random

from scripts import insert_synthetic_chunks_s08 as synthetic
from scripts.s08_common import Stopwatch, format_table, latency_summary, vector_literal


def test_vector_literal_is_pgvector_text():
    assert vector_literal([0.1, -0.25]) == "[0.1,-0.25]"


def test_format_table_aligns_columns():
    table = format_table(["a", "bb"], [["1", "2"], ["333", "4"]])

    lines = table.splitlines()
    assert lines[0].startswith("a    bb")
    assert lines[1].startswith("---  --")


def test_latency_summary_and_stopwatch():
    with Stopwatch() as timer:
        pass

    assert timer.elapsed_ms >= 0
    assert "mediana=2.00 ms" in latency_summary([1.0, 2.0, 3.0])
    assert "p95" in latency_summary([float(i) for i in range(30)])


def test_synthetic_texts_are_reproducible_with_a_seed():
    first = [synthetic.synthetic_text(random.Random(8), i) for i in range(3)]
    second = [synthetic.synthetic_text(random.Random(8), i) for i in range(3)]

    assert first == second
    assert first[0].endswith("[synthetic #0]")

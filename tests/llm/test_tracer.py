"""Tests for LLM call tracing."""

import json
import tempfile
from pathlib import Path

import pytest

from llm.tracer import LLMTracer


class TestLLMTracer:
    """Tests for LLMTracer."""

    def test_tracer_creates_directories(self):
        """Test that tracer creates output directories."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tracer = LLMTracer(Path(tmpdir), run_id="test_run", enabled=True)
            assert tracer.output_dir.exists()
            assert (tracer.output_dir / "..").resolve() == Path(tmpdir).resolve() / "debug"

    def test_tracer_disabled_does_nothing(self):
        """Test that disabled tracer doesn't log anything."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tracer = LLMTracer(Path(tmpdir), run_id="test_run", enabled=False)
            tracer.log(
                strategy="test",
                paper_id="1",
                model="gpt-4",
                prompt="test prompt",
                response="test response",
                tokens={"total": 100},
                latency_ms=100,
            )
            # No file should be created when disabled
            assert not tracer.trace_file.exists()

    def test_tracer_logs_to_jsonl(self):
        """Test that tracer logs to JSONL file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tracer = LLMTracer(Path(tmpdir), run_id="test_run", enabled=True)
            tracer.log(
                strategy="zero_shot_iclr",
                paper_id="304",
                model="gpt-4-turbo",
                prompt="Review this paper...",
                response="This is a good paper.",
                tokens={"prompt": 100, "completion": 50, "total": 150},
                latency_ms=1500,
                cost_usd=0.025,
            )

            assert tracer.trace_file.exists()
            with open(tracer.trace_file) as f:
                line = f.readline()
                trace = json.loads(line)

            assert trace["strategy"] == "zero_shot_iclr"
            assert trace["paper_id"] == "304"
            assert trace["model"] == "gpt-4-turbo"
            assert trace["tokens"]["total"] == 150
            assert trace["latency_ms"] == 1500

    def test_tracer_logs_errors(self):
        """Test that tracer logs errors to separate file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tracer = LLMTracer(Path(tmpdir), run_id="test_run", enabled=True)
            tracer.log(
                strategy="test",
                paper_id="1",
                model="gpt-4",
                prompt="test",
                response=None,
                tokens={},
                latency_ms=0,
                error="Rate limit exceeded",
            )

            assert tracer.error_file.exists()
            with open(tracer.error_file) as f:
                error_log = f.read()
            assert "Rate limit exceeded" in error_log

    def test_tracer_increments_call_count(self):
        """Test that tracer increments call count."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tracer = LLMTracer(Path(tmpdir), run_id="test_run", enabled=True)

            for i in range(3):
                tracer.log(
                    strategy="test",
                    paper_id=str(i),
                    model="gpt-4",
                    prompt="test",
                    response="response",
                    tokens={},
                    latency_ms=100,
                )

            with open(tracer.trace_file) as f:
                lines = f.readlines()

            assert len(lines) == 3
            traces = [json.loads(line) for line in lines]
            assert traces[0]["call_id"] == "test_run_0001"
            assert traces[1]["call_id"] == "test_run_0002"
            assert traces[2]["call_id"] == "test_run_0003"


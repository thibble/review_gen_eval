"""LLM call tracing for debugging."""

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class LLMTrace:
    """Single LLM call trace."""

    timestamp: str
    run_id: str
    call_id: str
    strategy: str
    paper_id: str
    model: str
    prompt: str
    response: str | None
    tokens: dict
    latency_ms: float
    cost_usd: float
    error: str | None


class LLMTracer:
    """Traces all LLM calls to JSONL file for debugging."""

    def __init__(self, output_dir: Path, run_id: str, enabled: bool = True):
        """Initialize tracer.

        Args:
            output_dir: Base output directory
            run_id: Unique run identifier
            enabled: Whether to enable tracing
        """
        self.enabled = enabled
        self.run_id = run_id
        self.output_dir = output_dir / "debug" / run_id
        self.trace_file = self.output_dir / "traces.jsonl"
        self.error_file = self.output_dir / "errors.log"
        self._call_count = 0

        if self.enabled:
            self.output_dir.mkdir(parents=True, exist_ok=True)

    def log(
        self,
        strategy: str,
        paper_id: str,
        model: str,
        prompt: str,
        response: str | None,
        tokens: dict,
        latency_ms: float,
        cost_usd: float = 0.0,
        error: str | None = None,
    ) -> None:
        """Log a single LLM call."""
        if not self.enabled:
            return

        self._call_count += 1
        trace = LLMTrace(
            timestamp=datetime.utcnow().isoformat() + "Z",
            run_id=self.run_id,
            call_id=f"{self.run_id}_{self._call_count:04d}",
            strategy=strategy,
            paper_id=paper_id,
            model=model,
            prompt=prompt,
            response=response,
            tokens=tokens,
            latency_ms=latency_ms,
            cost_usd=cost_usd,
            error=error,
        )

        with open(self.trace_file, "a") as f:
            f.write(json.dumps(asdict(trace)) + "\n")

        if error:
            with open(self.error_file, "a") as f:
                f.write(f"[{trace.timestamp}] {trace.call_id}: {error}\n")
            logger.error(f"LLM error for {paper_id}: {error}")


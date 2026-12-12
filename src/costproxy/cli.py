"""Command line: serve the proxy, or run the false-hit eval and its gate.

``costproxy eval`` sweeps the similarity threshold and prints the true-hit and false-hit rate at each.
``costproxy eval --check`` is the CI gate: it measures at the configured threshold and exits non-zero
if the false-hit rate breaks its ceiling (or the true-hit rate its floor), so a change that makes the
cache serve more wrong answers fails the build.
"""

from __future__ import annotations

import typer

from costproxy.config import get_settings
from costproxy.eval import GateThresholds, check_gate, measure, sweep

app = typer.Typer(add_completion=False, help="OpenAI-compatible caching proxy with a measured false-hit rate.")

# The gate rides at the configured operating point. At the default threshold (0.98) the adversarial
# false-hit rate is 0, so the ceiling is 0: any change that lets a wrong answer through fails CI.
GATE = GateThresholds(max_false_hit_rate=0.0, min_true_hit_rate=0.0)
SWEEP_POINTS = [0.80, 0.84, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98]


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Run the proxy (binds localhost by default)."""
    import uvicorn

    uvicorn.run("costproxy.app:app", host=host, port=port)


@app.command(name="eval")
def run(check: bool = False) -> None:
    """Sweep the false-hit/true-hit tradeoff; with --check, gate at the configured threshold."""
    if not check:
        for report in sweep(SWEEP_POINTS):
            typer.echo(report.as_row())
        return
    threshold = get_settings().similarity_threshold
    report = measure(threshold)
    typer.echo(report.as_row())
    failures = check_gate(report, GATE)
    if failures:
        for failure in failures:
            typer.echo(f"FAIL  {failure}")
        raise typer.Exit(code=1)
    typer.echo("gate passed")


if __name__ == "__main__":
    app()

"""Minimal HTTP application boundary for the ClinWeave backend."""

from fastapi import FastAPI

app = FastAPI(
    title="ClinWeave",
    version="0.1.0",
    description="Foundation API for the ClinWeave incident-management research platform.",
)


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    """Return a process-level liveness response for development smoke tests."""

    return {"status": "ok"}

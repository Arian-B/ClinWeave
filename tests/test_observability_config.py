from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.smoke_observability import NonRetryableQueryError, query_loki

ROOT = Path(__file__).parents[1]


def test_observability_components_are_explicitly_versioned() -> None:
    compose = (ROOT / "compose.yaml").read_text()

    assert "otel/opentelemetry-collector-contrib:0.109.0" in compose
    assert "prom/prometheus:v2.54.1" in compose
    assert "grafana/tempo:2.6.1" in compose
    assert "grafana/loki:3.1.1" in compose
    assert "grafana/grafana:11.2.0" in compose


def test_healthcare_services_keep_backend_isolation_and_gateway_gets_ingress() -> None:
    compose = (ROOT / "compose.yaml").read_text()

    assert "clinweave-net" in compose
    assert "internal: true" in compose
    assert "clinweave-ingress" in compose
    assert '"127.0.0.1:8100:8000"' in compose

    gateway_block = compose.split("  gateway:", 1)[1].split("  auth:", 1)[0]
    assert "clinweave-ingress" in gateway_block
    for service in ("auth", "ehr", "lab", "pharmacy", "billing", "records-store"):
        block = compose.split(f"  {service}:", 1)[1]
        next_service = block.find("\n  ")
        if next_service != -1:
            block = block[:next_service]
        assert "clinweave-ingress" not in block


def test_collector_routes_all_telemetry_signals() -> None:
    config = (ROOT / "observability/otel-collector-config.yaml").read_text()

    assert "traces:" in config and "otlp/tempo" in config
    assert "metrics:" in config and "prometheus" in config
    assert "logs:" in config and "otlphttp/loki" in config


def test_dashboard_is_valid_json_and_uses_bounded_metric_dimensions() -> None:
    dashboard = json.loads((ROOT / "observability/grafana/dashboards/service-observability.json").read_text())
    expressions = [target["expr"] for panel in dashboard["panels"] for target in panel["targets"]]

    assert expressions
    assert all("patient" not in expression.lower() for expression in expressions)
    assert all("correlation" not in expression.lower() for expression in expressions)


def test_loki_smoke_query_uses_nonempty_selector_and_own_correlation_id() -> None:
    smoke_script = (ROOT / "scripts/smoke_observability.py").read_text()

    assert '{service_name=~".+"}' in smoke_script
    assert "query_loki(client, correlation_id)" in smoke_script
    assert "{} |=" not in smoke_script
    assert "NonRetryableQueryError" in smoke_script


def test_loki_http_400_is_not_treated_as_ingestion_delay() -> None:
    class RejectedResponse:
        status_code = 400
        text = "parse error"

    class FakeClient:
        def get(self, *args: object, **kwargs: object) -> RejectedResponse:
            return RejectedResponse()

    with pytest.raises(NonRetryableQueryError):
        query_loki(FakeClient(), "smoke-correlation")

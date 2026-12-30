"""Optional edge-aware GATv2-GRU RCA model.

The model is deliberately isolated from the healthcare runtime.  PyTorch and
PyTorch Geometric are imported only when :class:`GATv2GRURCA` is constructed,
so importing ``clinweave.ml`` remains dependency-free.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .evaluation import RCAOutput
from .inventory import SERVICES
from .tensor_adapter import EDGE_FEATURE_WIDTH, NODE_FEATURE_WIDTH, SERVICE_COUNT, TensorTemporalBatch


GAT_GRU_SCHEMA_VERSION = "2.3B-1"


class GATGRUError(ValueError):
    """Raised when the optional GATv2-GRU runtime or tensor contract is invalid."""


@dataclass(frozen=True)
class GATv2GRUConfig:
    """Deterministic architecture settings for the compact RCA model."""

    hidden_dim: int = 32
    attention_heads: int = 2
    dropout: float = 0.1
    reverse_message_direction: bool = False
    use_spatial_encoder: bool = True
    use_temporal_encoder: bool = True
    use_edge_attributes: bool = True
    use_feature_masks: bool = True
    use_observed_node_mask: bool = True
    random_seed: int = 0

    def __post_init__(self) -> None:
        if self.hidden_dim <= 0:
            raise GATGRUError("hidden_dim must be positive")
        if self.attention_heads <= 0:
            raise GATGRUError("attention_heads must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise GATGRUError("dropout must be in [0,1)")

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _runtime() -> tuple[Any, Any, Any]:
    try:
        import torch
        from torch import nn
        from torch_geometric.nn import GATv2Conv
    except ImportError as exc:
        raise GATGRUError("PyTorch and PyTorch Geometric are required for GATv2-GRU") from exc
    return torch, nn, GATv2Conv


def _build_module(torch: Any, nn: Any, gatv2_conv: Any, config: GATv2GRUConfig) -> Any:
    """Create the actual framework module after optional dependencies load."""

    class _Implementation(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # 30 values + 30 explicit value masks + one observed-node flag.
            self.input_projection = nn.Linear(NODE_FEATURE_WIDTH + 1, config.hidden_dim)
            self.spatial = gatv2_conv(
                config.hidden_dim,
                config.hidden_dim,
                heads=config.attention_heads,
                concat=False,
                edge_dim=EDGE_FEATURE_WIDTH,
                add_self_loops=False,
                dropout=config.dropout,
            )
            self.spatial_norm = nn.LayerNorm(config.hidden_dim)
            self.dropout = nn.Dropout(config.dropout)
            self.temporal = nn.GRU(
                input_size=config.hidden_dim,
                hidden_size=config.hidden_dim,
                num_layers=1,
                batch_first=True,
            )
            self.scoring_head = nn.Linear(config.hidden_dim, 1)

        @staticmethod
        def _validate_batch(batch: TensorTemporalBatch) -> None:
            if not isinstance(batch, TensorTemporalBatch):
                raise GATGRUError("model input must be a TensorTemporalBatch")
            if batch.batch_size < 1 or batch.max_time < 1:
                raise GATGRUError("temporal batch must contain at least one non-padded step")
            if len(batch.step_sample_indices) != batch.max_time:
                raise GATGRUError("step index count does not match temporal graph count")
            lengths = batch.sequence_lengths.tolist()
            if len(lengths) != batch.batch_size or any(length < 1 or length > batch.max_time for length in lengths):
                raise GATGRUError("invalid temporal sequence lengths")
            if tuple(batch.time_padding_mask.shape) != (batch.batch_size, batch.max_time):
                raise GATGRUError("time padding mask shape does not match batch")
            expected_padding = torch.arange(batch.max_time, device=batch.sequence_lengths.device).unsqueeze(0) >= batch.sequence_lengths.unsqueeze(1)
            if not torch.equal(batch.time_padding_mask.bool().cpu(), expected_padding.bool().cpu()):
                raise GATGRUError("time padding mask does not match sequence lengths")

        def _node_input(self, graph: Any) -> Any:
            x = graph.x.float()
            if tuple(x.shape)[-1] != NODE_FEATURE_WIDTH:
                raise GATGRUError("node feature tensor must have width 60")
            if not config.use_feature_masks:
                x = torch.cat((x[:, : NODE_FEATURE_WIDTH // 2], torch.zeros_like(x[:, NODE_FEATURE_WIDTH // 2 :])), dim=1)
            observed = graph.observed_node_mask.bool()
            if tuple(observed.shape) != (x.shape[0],):
                raise GATGRUError("observed-node mask is not aligned with node features")
            observed_column = observed.float().unsqueeze(1) if config.use_observed_node_mask else torch.zeros_like(observed.float().unsqueeze(1))
            return torch.cat((x, observed_column), dim=1)

        def _spatial_step(self, graph: Any) -> Any:
            node_input = self._node_input(graph)
            projected = self.input_projection(node_input)
            residual = projected
            edge_index = graph.edge_index.long()
            edge_attr = graph.edge_attr.float()
            if tuple(edge_attr.shape) != (edge_index.shape[1], EDGE_FEATURE_WIDTH):
                raise GATGRUError("edge attributes must have shape [E,6]")
            if config.reverse_message_direction and edge_index.shape[1]:
                # This is an explicit computational ablation only.  The
                # observed edge direction remains caller -> callee in data.
                edge_index = edge_index.flip(0)
            if not config.use_edge_attributes and edge_attr.numel():
                edge_attr = torch.zeros_like(edge_attr)
            if not config.use_spatial_encoder or edge_index.shape[1] == 0:
                message = torch.zeros_like(residual)
            else:
                message = self.spatial(projected, edge_index, edge_attr)
            return self.dropout(self.spatial_norm(residual + message))

        def forward(self, batch: TensorTemporalBatch) -> Any:
            self._validate_batch(batch)
            batch_size = batch.batch_size
            step_embeddings: list[Any] = []
            for time_index, graph in enumerate(batch.graphs):
                embeddings = self._spatial_step(graph)
                indices = batch.step_sample_indices[time_index].to(embeddings.device)
                if indices.numel() * SERVICE_COUNT != embeddings.shape[0]:
                    raise GATGRUError("PyG graph batch is not aligned to seven-service samples")
                if indices.numel() != len(set(indices.detach().cpu().tolist())) or any(
                    index < 0 or index >= batch_size for index in indices.detach().cpu().tolist()
                ):
                    raise GATGRUError("temporal step contains invalid or duplicate sample indices")
                expected_indices = [index for index, length in enumerate(batch.sequence_lengths.tolist()) if time_index < length]
                if indices.detach().cpu().tolist() != expected_indices:
                    raise GATGRUError("temporal step indices do not match the padding contract")
                full = embeddings.new_zeros((batch_size, SERVICE_COUNT, config.hidden_dim))
                full[indices] = embeddings.reshape(-1, SERVICE_COUNT, config.hidden_dim)
                step_embeddings.append(full)

            temporal = torch.stack(step_embeddings, dim=1)  # [B,T,7,H]
            lengths = batch.sequence_lengths.to(temporal.device)
            if config.use_temporal_encoder:
                # Packed sequences ensure padded time steps never alter the
                # service-level hidden state, including when dropout is active.
                service_sequences = temporal.permute(0, 2, 1, 3).reshape(
                    batch_size * SERVICE_COUNT, batch.max_time, config.hidden_dim
                )
                service_lengths = lengths.repeat_interleave(SERVICE_COUNT).detach().cpu()
                packed = nn.utils.rnn.pack_padded_sequence(
                    service_sequences,
                    service_lengths,
                    batch_first=True,
                    enforce_sorted=False,
                )
                _, hidden = self.temporal(packed)
                service_hidden = hidden[-1].reshape(batch_size, SERVICE_COUNT, config.hidden_dim)
            else:
                last_indices = lengths - 1
                service_hidden = temporal[torch.arange(batch_size, device=temporal.device), last_indices]
            logits = self.scoring_head(service_hidden).squeeze(-1)
            if logits.shape != (batch_size, SERVICE_COUNT) or not bool(torch.isfinite(logits).all()):
                raise GATGRUError("model produced invalid seven-service logits")
            return logits

    return _Implementation()


class GATv2GRURCA:
    """Wrapper exposing an optional PyTorch module through a stable RCA API.

    The wrapper keeps importing ``clinweave.ml`` safe when the optional ML
    environment is absent.  Its ``parameters``, ``state_dict``, ``train`` and
    ``eval`` methods delegate to the underlying ``torch.nn.Module``.
    """

    def __init__(self, config: GATv2GRUConfig | None = None) -> None:
        self.config = config or GATv2GRUConfig()
        torch, nn, gatv2_conv = _runtime()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.config.random_seed)
            self._module = _build_module(torch, nn, gatv2_conv, self.config)

    def __getattr__(self, name: str) -> Any:
        """Delegate standard module helpers while keeping imports lazy."""
        if name in {"_module", "config"}:
            raise AttributeError(name)
        module = object.__getattribute__(self, "_module")
        return getattr(module, name)

    def __call__(self, batch: TensorTemporalBatch) -> Any:
        return self._module(batch)

    def forward(self, batch: TensorTemporalBatch) -> Any:
        return self._module(batch)

    def parameters(self, recurse: bool = True) -> Any:
        return self._module.parameters(recurse=recurse)

    def named_parameters(self, prefix: str = "", recurse: bool = True) -> Any:
        return self._module.named_parameters(prefix=prefix, recurse=recurse)

    def state_dict(self, *args: Any, **kwargs: Any) -> Any:
        return self._module.state_dict(*args, **kwargs)

    def load_state_dict(self, state_dict: Any, *args: Any, **kwargs: Any) -> Any:
        return self._module.load_state_dict(state_dict, *args, **kwargs)

    def train(self, mode: bool = True) -> "GATv2GRURCA":
        self._module.train(mode)
        return self

    def eval(self) -> "GATv2GRURCA":
        self._module.eval()
        return self

    def to(self, *args: Any, **kwargs: Any) -> "GATv2GRURCA":
        self._module.to(*args, **kwargs)
        return self

    def parameter_count(self) -> int:
        return sum(int(parameter.numel()) for parameter in self._module.parameters())

    def architecture(self) -> dict[str, object]:
        return {
            "schema_version": GAT_GRU_SCHEMA_VERSION,
            "model": "edge-aware-gatv2-gru",
            "services": list(SERVICES),
            "config": self.config.as_dict(),
            "node_input_shape": [SERVICE_COUNT, NODE_FEATURE_WIDTH],
            "edge_input_shape": ["E_t", EDGE_FEATURE_WIDTH],
            "output_shape": [SERVICE_COUNT],
            "parameter_count": self.parameter_count(),
            "observed_edge_direction": "caller_to_callee",
            "self_loops": False,
        }

    def predict_outputs(self, batch: TensorTemporalBatch) -> tuple[RCAOutput, ...]:
        """Return shared evaluation outputs without exposing metadata as input."""
        self.eval()
        logits = self(batch).detach().cpu().tolist()
        return tuple(RCAOutput.from_scores(row) for row in logits)


def model_parameter_count(model: GATv2GRURCA) -> int:
    """Return a validated parameter count for reporting and smoke checks."""
    count = model.parameter_count()
    if count <= 0:
        raise GATGRUError("model has no trainable parameters")
    return count

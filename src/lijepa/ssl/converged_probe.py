"""Converged linear and MLP probes fitted on cached probe-head inputs of an SSL checkpoint."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

import torch as th
import torch.nn.functional as F
from torch import Tensor, nn

from lijepa.data.part_feature_dataset import ParTBatch
from lijepa.ssl.probe_pass import ProbePassSource

LINEAR_PROBE_ATTRIBUTE = "_linear_probe"
_INNER_ITERATIONS = 20
_HISTORY_SIZE = 50
_STALL_LOSS_CHANGE = 1e-12
_MAX_RESTARTS = 20


class ProbeLoss(Enum):
    """Training loss of a probe fit.

    Parameters:
        CROSS_ENTROPY: Multiclass cross-entropy on integer labels; the head has one output per class.
        BINARY_CROSS_ENTROPY: Binary cross-entropy with logits on labels in {0, 1}; the head has one output.
    """

    CROSS_ENTROPY = "cross_entropy"
    BINARY_CROSS_ENTROPY = "binary_cross_entropy"


@dataclass(frozen=True)
class ProbeFit:
    """Outcome of one full-batch L-BFGS probe fit.

    Parameters:
        val_accuracy: Accuracy on the validation features.
        iterations: L-BFGS iterations run.
        converged: Whether the gradient norm fell below the tolerance before the iteration cap.
    """

    val_accuracy: float
    iterations: int
    converged: bool


@dataclass(frozen=True)
class HeadResult:
    """Linear and MLP probe fits for one probe head.

    Parameters:
        linear: Linear probe fit.
        mlp: MLP probe fit.
    """

    linear: ProbeFit
    mlp: ProbeFit


@dataclass
class HeadFeatures:
    """Probe-head inputs and aligned labels of one head.

    Parameters:
        features: Per-jet probe-head inputs, shape (num_jets, embedding_dim).
        labels: Per-jet class labels, shape (num_jets,).
    """

    features: Tensor
    labels: Tensor


class ProbeInputCollector:
    """Records the inputs of every linear probe head of a module with forward pre-hooks.

    Args:
        module: Module whose submodules named `_linear_probe` are observed. Head names are the
            submodule paths with that suffix removed, in registration order.
    """

    def __init__(self, module: nn.Module) -> None:
        self._staged: dict[str, Tensor] = {}
        self._features: dict[str, list[Tensor]] = {}
        self._labels: list[Tensor] = []
        self._handles = []
        for path, submodule in module.named_modules():
            if path.split(".")[-1] != LINEAR_PROBE_ATTRIBUTE:
                continue
            head_name = path.removesuffix(LINEAR_PROBE_ATTRIBUTE).rstrip(".")
            self._features[head_name] = []
            self._handles.append(
                submodule.register_forward_pre_hook(self._make_hook(head_name))
            )

    @property
    def num_jets(self) -> int:
        """Number of jets committed so far."""
        return sum(int(labels.shape[0]) for labels in self._labels)

    def commit(self, labels: Tensor | None) -> None:
        """Stores the inputs staged during the last pass together with its labels.

        Args:
            labels: Labels returned by the pass; None discards the staged inputs.
        """
        staged, self._staged = self._staged, {}
        if labels is None:
            return
        if set(staged) != set(self._features):
            raise RuntimeError(
                f"Pass staged inputs for {sorted(staged)}, expected {sorted(self._features)}"
            )
        for head_name, features in staged.items():
            if features.shape[0] != labels.shape[0]:
                raise RuntimeError(
                    f"Head {head_name!r} saw {features.shape[0]} rows for {labels.shape[0]} labels"
                )
            self._features[head_name].append(features.float().cpu())
        self._labels.append(labels.cpu())

    def results(self, max_jets: int | None = None) -> dict[str, HeadFeatures]:
        """Concatenates the committed rows per head.

        Args:
            max_jets: Keep only the first `max_jets` rows when set.

        Returns:
            Head name to its features and labels.
        """
        labels = th.cat(self._labels)[:max_jets]
        return {
            head_name: HeadFeatures(th.cat(chunks)[:max_jets], labels)
            for head_name, chunks in self._features.items()
        }

    def remove(self) -> None:
        """Removes the hooks."""
        for handle in self._handles:
            handle.remove()

    def _make_hook(self, head_name: str):
        def hook(_module: nn.Module, args: tuple[Tensor, ...]) -> None:
            self._staged[head_name] = args[0].detach()

        return hook


def collect_probe_features(
    module: ProbePassSource,
    batches: Iterable[ParTBatch],
    num_jets: int,
    device: th.device,
    precision: str,
) -> dict[str, HeadFeatures]:
    """Runs the module's validation-time encoding over batches and collects the probe-head inputs.

    Args:
        module: SSL module on `device`, in eval mode.
        batches: Batches to encode.
        num_jets: Stop after this many jets.
        device: Device the module lives on.
        precision: The checkpoint's training `trainer.precision`, `bf16-mixed` or `32-true`; the
            encoding runs under the same precision the checkpoint was trained in.

    Returns:
        Head name to its features and labels, truncated to `num_jets` rows.

    Raises:
        ValueError: If `precision` is neither `bf16-mixed` nor `32-true`.
    """
    if precision not in ("bf16-mixed", "32-true"):
        raise ValueError(f"Unsupported trainer.precision {precision!r}; expected 'bf16-mixed' or '32-true'")
    assert isinstance(module, nn.Module)
    collector = ProbeInputCollector(module)
    try:
        with th.no_grad(), th.autocast(device.type, dtype=th.bfloat16, enabled=precision == "bf16-mixed"):
            for batch in batches:
                moved = module.transfer_batch_to_device(batch, device, 0)  # type: ignore[attr-defined]
                collector.commit(module.probe_pass(moved))
                if collector.num_jets >= num_jets:
                    break
    finally:
        collector.remove()
    if collector.num_jets < num_jets:
        raise RuntimeError(f"Collected {collector.num_jets} jets, requested {num_jets}")
    return collector.results(num_jets)


def fit_linear_probe(
    train: HeadFeatures,
    val: HeadFeatures,
    num_classes: int,
    l2: float = 1e-5,
    max_iterations: int = 5000,
    gradient_tolerance: float = 1e-4,
) -> ProbeFit:
    """Fits a linear probe on train-standardised features with full-batch L-BFGS in float64.

    Args:
        train: Training features and labels.
        val: Validation features and labels.
        num_classes: Number of classes.
        l2: Squared-weight penalty coefficient.
        max_iterations: Iteration cap.
        gradient_tolerance: Largest absolute gradient component that counts as converged.

    Returns:
        The fit; `converged` is False when the iteration cap or the restart limit was reached first.
    """
    _, fit = fit_linear_head(train, val, num_classes, l2, max_iterations, gradient_tolerance)
    return fit


def fit_linear_head(
    train: HeadFeatures,
    val: HeadFeatures,
    num_outputs: int,
    l2: float = 1e-5,
    max_iterations: int = 5000,
    gradient_tolerance: float = 1e-4,
    seed: int | None = None,
    loss: ProbeLoss = ProbeLoss.CROSS_ENTROPY,
) -> tuple[nn.Linear, ProbeFit]:
    """Fits a linear head on train-standardised features and folds the standardisation into it.

    The fit runs full-batch L-BFGS in float64. The returned head maps raw features to the logits the
    fitted head gives on standardised features.

    Args:
        train: Training features and labels.
        val: Validation features and labels.
        num_outputs: Number of head outputs; 1 for binary cross-entropy.
        l2: Squared-weight penalty coefficient.
        max_iterations: Iteration cap.
        gradient_tolerance: Largest absolute gradient component that counts as converged.
        seed: None starts from zero weights; an int starts from the default `nn.Linear` initialisation
            drawn with that seed, leaving the global random state untouched.
        loss: Training loss; `BINARY_CROSS_ENTROPY` requires `num_outputs == 1` and labels in {0, 1}.

    Returns:
        The float32 CPU head acting on raw features, and the fit statistics measured on the
        standardised features; `converged` is False when the iteration cap or the restart limit was
        reached first.

    Raises:
        ValueError: If binary cross-entropy is requested with more than one output.
    """
    if loss is ProbeLoss.BINARY_CROSS_ENTROPY and num_outputs != 1:
        raise ValueError(f"Binary cross-entropy needs a single output, got {num_outputs}")
    mean, std = _train_statistics(train.features)
    train_standard, val_standard = _standardise(train.features, val.features)
    head = _build_linear_head(train.features.shape[1], num_outputs, seed)
    fit = _fit_head(
        head, train_standard, train.labels, val_standard, val.labels, l2, max_iterations, gradient_tolerance, loss
    )
    return _fold_standardisation(head, mean, std), fit


def fit_mlp_probe(
    train: HeadFeatures,
    val: HeadFeatures,
    num_classes: int,
    hidden_dim: int,
    num_layers: int,
    l2: float = 1e-5,
    max_iterations: int = 5000,
    gradient_tolerance: float = 1e-4,
    seed: int = 0,
) -> ProbeFit:
    """Fits a GELU MLP probe on train-standardised features with full-batch L-BFGS in float32.

    Args:
        train: Training features and labels.
        val: Validation features and labels.
        num_classes: Number of classes.
        hidden_dim: Hidden width.
        num_layers: Number of linear layers including the output layer.
        l2: Squared-weight penalty coefficient.
        max_iterations: Iteration cap.
        gradient_tolerance: Largest absolute gradient component that counts as converged.
        seed: Initialisation seed.

    Returns:
        The fit; `converged` is False when the iteration cap or the restart limit was reached first.
    """
    train_standard, val_standard = _standardise(train.features, val.features)
    generator_state = th.random.get_rng_state()
    th.manual_seed(seed)
    head = _build_mlp(train.features.shape[1], hidden_dim, num_layers, num_classes)
    th.random.set_rng_state(generator_state)
    return _fit_head(
        head,
        train_standard.float(),
        train.labels,
        val_standard.float(),
        val.labels,
        l2,
        max_iterations,
        gradient_tolerance,
    )


def _build_mlp(
    in_features: int, hidden_dim: int, num_layers: int, num_classes: int
) -> nn.Sequential:
    """GELU MLP with `num_layers` linear layers, the last one being the output layer."""
    widths = [in_features] + [hidden_dim] * (num_layers - 1) + [num_classes]
    layers: list[nn.Module] = []
    for index in range(num_layers):
        layers.append(nn.Linear(widths[index], widths[index + 1]))
        if index < num_layers - 1:
            layers.append(nn.GELU())
    return nn.Sequential(*layers)


def _build_linear_head(in_features: int, num_outputs: int, seed: int | None) -> nn.Linear:
    """Float64 linear head, zero-initialised for a None seed and randomly initialised otherwise."""
    if seed is None:
        head = nn.Linear(in_features, num_outputs).double()
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
        return head
    generator_state = th.random.get_rng_state()
    th.manual_seed(seed)
    head = nn.Linear(in_features, num_outputs).double()
    th.random.set_rng_state(generator_state)
    return head


def _fold_standardisation(head: nn.Linear, mean: Tensor, std: Tensor) -> nn.Linear:
    """Float32 CPU copy of the head with `W / std` weights and `b - W . mean / std` bias."""
    with th.no_grad():
        weight = head.weight.detach().cpu().double() / std
        bias = head.bias.detach().cpu().double() - (weight * mean).sum(dim=1)
    with th.random.fork_rng(devices=[]):
        folded = nn.Linear(head.in_features, head.out_features)
    folded.weight.data = weight.float()
    folded.bias.data = bias.float()
    return folded


def _train_statistics(train_features: Tensor) -> tuple[Tensor, Tensor]:
    """Training mean and clamped standard deviation per feature in float64, each of shape (1, dim)."""
    train64 = train_features.double()
    return train64.mean(dim=0, keepdim=True), train64.std(dim=0, keepdim=True).clamp_min(1e-12)


def _standardise(train_features: Tensor, val_features: Tensor) -> tuple[Tensor, Tensor]:
    """Standardises both feature sets with the training mean and standard deviation in float64."""
    mean, std = _train_statistics(train_features)
    return (train_features.double() - mean) / std, (val_features.double() - mean) / std


def _loss(kind: ProbeLoss, logits: Tensor, targets: Tensor) -> Tensor:
    """Data term of the training loss selected by `kind`."""
    if kind is ProbeLoss.BINARY_CROSS_ENTROPY:
        return F.binary_cross_entropy_with_logits(logits.squeeze(1), targets.to(logits.dtype))
    return F.cross_entropy(logits, targets)


def _fit_head(
    head: nn.Module,
    train_features: Tensor,
    train_labels: Tensor,
    val_features: Tensor,
    val_labels: Tensor,
    l2: float,
    max_iterations: int,
    gradient_tolerance: float,
    loss_kind: ProbeLoss = ProbeLoss.CROSS_ENTROPY,
) -> ProbeFit:
    """Runs full-batch L-BFGS until the largest gradient component falls below the tolerance."""
    device = th.device("cuda" if th.cuda.is_available() else "cpu")
    head = head.to(device)
    inputs = train_features.to(device)
    targets = train_labels.to(device)
    weights = [parameter for name, parameter in head.named_parameters() if name.endswith("weight")]

    def closure() -> Tensor:
        for parameter in head.parameters():
            parameter.grad = None
        penalty = 0.5 * l2 * sum(weight.pow(2).sum() for weight in weights)
        loss = _loss(loss_kind, head(inputs), targets) + penalty
        loss.backward()
        return loss

    def make_optimizer() -> th.optim.LBFGS:
        # Torch's own early exits are disabled; the outer loop decides convergence from the gradient.
        return th.optim.LBFGS(
            head.parameters(),
            lr=1.0,
            max_iter=_INNER_ITERATIONS,
            tolerance_grad=0.0,
            tolerance_change=0.0,
            history_size=_HISTORY_SIZE,
            line_search_fn="strong_wolfe",
        )

    optimizer = make_optimizer()
    restarts, previous, iterations, converged = 0, float("inf"), 0, False
    while iterations < max_iterations:
        loss = float(optimizer.step(closure).detach())
        iterations += _INNER_ITERATIONS
        # A step that leaves the loss unchanged is a failed line search; a fresh optimizer clears the curvature history.
        if abs(previous - loss) < _STALL_LOSS_CHANGE:
            restarts += 1
            if restarts > _MAX_RESTARTS:
                break
            optimizer = make_optimizer()
        previous = loss
        closure()
        if _max_gradient(head) < gradient_tolerance:
            converged = True
            break
    closure()
    return ProbeFit(
        val_accuracy=_accuracy(head, val_features.to(device), val_labels.to(device)),
        iterations=iterations,
        converged=converged or _max_gradient(head) < gradient_tolerance,
    )


def _max_gradient(head: nn.Module) -> float:
    """Largest absolute gradient component over the head's parameters."""
    gradients = [parameter.grad for parameter in head.parameters() if parameter.grad is not None]
    return max(float(gradient.abs().max()) for gradient in gradients)


def _accuracy(head: nn.Module, features: Tensor, labels: Tensor) -> float:
    """Accuracy of the head on the features; a single-output head predicts class 1 when its logit is positive."""
    with th.no_grad():
        logits = head(features)
        predictions = (logits.squeeze(1) > 0).long() if logits.shape[1] == 1 else logits.argmax(dim=1)
        return float((predictions == labels.long()).float().mean())

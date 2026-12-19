"""Stage-2 C1--C8 crop classifiers; importing this module never downloads weights.

Cascade class order is [Bg, Infectious, Sunburn, Mixed]. Detector annotation
IDs remain [Infectious=0, Sunburn=1, Mixed=2] and must be shifted by the caller.
Run ``python scripts/stage2_models.py --self-test`` for synthetic head checks.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


VARIANTS = tuple(f"C{i}" for i in range(1, 9))
CLASS_NAMES = ("Background", "Infectious", "Sunburn", "Mixed")


def _variant(value: str) -> str:
    value = str(value).upper()
    if value not in VARIANTS:
        raise ValueError(f"Unknown variant {value!r}; choose one of {VARIANTS}")
    return value


def _logits(outputs: Mapping[str, Any] | Tensor) -> Tensor:
    value = outputs["logits"] if isinstance(outputs, Mapping) else outputs
    if not isinstance(value, Tensor) or value.ndim != 2:
        raise ValueError("Expected a two-dimensional logits tensor")
    return value


def factor_targets(targets: Tensor, *, dtype: torch.dtype = torch.float32) -> Tensor:
    """Map Bg/Inf/Sun/Mixed integer labels to 00/10/01/11 factor targets."""
    if targets.ndim != 1 or targets.dtype not in (torch.int32, torch.int64):
        raise ValueError("targets must be a one-dimensional integer tensor")
    if targets.numel() and (bool((targets < 0).any()) or bool((targets > 3).any())):
        raise ValueError("Cascade targets must lie in 0..3")
    return torch.stack(((targets == 1) | (targets == 3),
                        (targets == 2) | (targets == 3)), dim=-1).to(dtype=dtype)


def probabilities(
    outputs: Mapping[str, Any] | Tensor,
    variant: str,
    prior: Tensor | Sequence[float] | None = None,
    tau_prior: float = 0.0,
) -> Tensor:
    """Return normalized Nx4 probabilities in the common cascade class order.

    C3 has independent Inf/Sun/Mixed BCE channels, including 000 for Bg.
    To compare this nonexclusive output to four exclusive CE states we define
    foreground=1-prod(1-p) and conditional class probabilities p/sum(p).
    This is an explicit evaluation mapping, not a learned four-class posterior.
    C6 uses the product-Bernoulli joint [00,10,01,11]. Other heads use softmax.

    Optional prior correction is q_c / prior_c**tau, renormalized; priors must
    be positive, obtained solely from the relevant training partition.
    """
    variant = _variant(variant)
    logits = _logits(outputs).float()
    expected = 3 if variant == "C3" else 2 if variant == "C6" else 4
    if logits.shape[1] != expected:
        raise ValueError(f"{variant} requires {expected} logits, got {logits.shape[1]}")
    if variant == "C3":
        p = logits.sigmoid()
        background = (1.0 - p).prod(dim=-1, keepdim=True)
        foreground = 1.0 - background
        conditional = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        q = torch.cat((background, foreground * conditional), dim=-1)
    elif variant == "C6":
        p_i, p_s = logits.sigmoid().unbind(dim=-1)
        q = torch.stack(((1-p_i)*(1-p_s), p_i*(1-p_s),
                         (1-p_i)*p_s, p_i*p_s), dim=-1)
    else:
        q = logits.softmax(dim=-1)
    if not math.isfinite(tau_prior) or tau_prior < 0:
        raise ValueError("tau_prior must be finite and nonnegative")
    if tau_prior:
        if prior is None:
            raise ValueError("A strictly positive training prior is required")
        p_train = torch.as_tensor(prior, dtype=q.dtype, device=q.device)
        if p_train.shape != (4,) or not bool(torch.isfinite(p_train).all()) or bool((p_train <= 0).any()):
            raise ValueError("prior must contain four finite, strictly positive entries")
        q = (q.clamp_min(1e-12).log() - tau_prior*p_train.log()).softmax(dim=-1)
    return q


def loss(
    outputs: Mapping[str, Any] | Tensor,
    targets: Tensor,
    variant: str,
    aux_weight: float = 0.5,
) -> Tensor:
    """CE4, BCE3, factor BCE2, or CE4 + lambda * SUM(factor BCE).

    C3 averages BCE across samples and its three independent channels.
    C6 sums the two factor BCE terms per sample and averages over samples.
    C7/C8 use the same factor sum, exactly as in the protocol's equation.
    """
    variant = _variant(variant)
    z = _logits(outputs)
    bits = factor_targets(targets, dtype=z.dtype)
    if len(z) != len(targets) or not len(targets):
        raise ValueError("logits and nonempty targets must have equal batch length")
    expected = 3 if variant == "C3" else 2 if variant == "C6" else 4
    if z.shape[1] != expected:
        raise ValueError(f"{variant} requires {expected} output logits")
    if variant == "C3":
        binary = F.one_hot(targets.long(), num_classes=4)[:, 1:].to(z.dtype)
        return F.binary_cross_entropy_with_logits(z, binary)
    if variant == "C6":
        return F.binary_cross_entropy_with_logits(z, bits, reduction="none").sum(dim=-1).mean()
    result = F.cross_entropy(z, targets.long())
    if variant in ("C7", "C8"):
        if not math.isfinite(aux_weight) or aux_weight < 0:
            raise ValueError("aux_weight must be finite and nonnegative")
        aux = outputs.get("aux") if isinstance(outputs, Mapping) else None
        if not isinstance(aux, Tensor) or aux.shape != bits.shape:
            raise ValueError(f"{variant} requires two auxiliary factor logits per sample")
        auxiliary = F.binary_cross_entropy_with_logits(aux, bits, reduction="none").sum(dim=-1).mean()
        result = result + aux_weight*auxiliary
    return result


compute_loss = loss


class CSRAHead(nn.Module):
    """Single-head class-specific residual attention with shared classifiers.

    Implements GAP(score) + lambda * sum(softmax(T*score) * score), with
    per-class unit-norm 1x1 classifier weights. Attention is class-specific;
    this is the CSRA mechanism rather than a separately learned spatial gate.
    """

    def __init__(self, channels: int, classes: int = 4, *, temperature: float = 1.0, lam: float = 0.1):
        super().__init__()
        if temperature <= 0 or math.isnan(temperature):
            raise ValueError("CSRA temperature must be positive")
        if not math.isfinite(lam) or lam < 0:
            raise ValueError("CSRA lambda must be finite and nonnegative")
        self.weight = nn.Parameter(torch.empty(classes, channels, 1, 1))
        nn.init.normal_(self.weight, std=0.01)
        self.temperature = float(temperature)
        self.lam = float(lam)

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor]:
        weight = F.normalize(self.weight, p=2, dim=1, eps=1e-12)
        spatial = F.conv2d(features, weight).flatten(start_dim=2)
        if math.isinf(self.temperature):
            indices = spatial.argmax(dim=-1)
            attention = F.one_hot(indices, num_classes=spatial.shape[-1]).to(spatial.dtype)
        else:
            attention = (self.temperature*spatial).softmax(dim=-1)
        logits = spatial.mean(dim=-1) + self.lam*(attention*spatial).sum(dim=-1)
        return logits, attention.reshape(features.shape[0], -1, *features.shape[-2:])


class Stage2Classifier(nn.Module):
    """ConvNeXt-Tiny feature map and one explicitly selected ablation head.

    ``backbone`` injection enables offline synthetic checks. An injected
    backbone must return an NCHW tensor or a list/tuple ending in one, with
    feature_dim channels. Input resizing and normalization are caller-owned.
    """

    def __init__(
        self, variant: str = "C7", *, pretrained: bool = False,
        backbone: nn.Module | None = None, feature_dim: int = 768,
        aux_weight: float = 0.5, csra_temperature: float = 1.0,
        csra_lambda: float = 0.1,
    ):
        super().__init__()
        self.variant = _variant(variant)
        self.input_size = 224 if self.variant == "C1" else 384
        self.aux_weight = float(aux_weight)
        if not math.isfinite(self.aux_weight) or self.aux_weight < 0:
            raise ValueError("aux_weight must be finite and nonnegative")
        if feature_dim < 1:
            raise ValueError("feature_dim must be positive")
        if backbone is None:
            import timm
            # timm ConvNeXt feature extraction returns spatial NCHW maps.
            backbone = timm.create_model("convnext_tiny", pretrained=pretrained,
                                         features_only=True, out_indices=(-1,))
            feature_dim = int(backbone.feature_info.channels()[-1])
        self.backbone = backbone
        self.feature_dim = int(feature_dim)
        self.classifier: nn.Module | None = None
        self.attention_head: nn.Conv2d | None = None
        self.factor_heads: nn.ModuleList | None = None
        self.csra: CSRAHead | None = None
        if self.variant in ("C1", "C2", "C3"):
            self.classifier = nn.Linear(feature_dim, 3 if self.variant == "C3" else 4)
        elif self.variant == "C4":
            self.csra = CSRAHead(feature_dim, temperature=csra_temperature, lam=csra_lambda)
        else:
            self.attention_head = nn.Conv2d(feature_dim, 2, kernel_size=1)
            if self.variant in ("C6", "C7", "C8"):
                self.factor_heads = nn.ModuleList([nn.Linear(feature_dim, 1), nn.Linear(feature_dim, 1)])
            if self.variant != "C6":
                self.classifier = nn.Linear(feature_dim*(2 if self.variant == "C8" else 3), 4)

    def forward(self, x: Tensor) -> dict[str, Tensor | None]:
        features = self.backbone(x)
        if isinstance(features, (tuple, list)):
            features = features[-1]
        if not isinstance(features, Tensor) or features.ndim != 4 or features.shape[1] != self.feature_dim:
            raise ValueError("backbone must return NCHW maps with feature_dim channels")
        global_features = features.mean(dim=(-2, -1))
        aux = attention = None
        if self.csra is not None:
            logits, attention = self.csra(features)
        elif self.attention_head is None:
            logits = self.classifier(global_features)
        else:
            attention = self.attention_head(features).flatten(start_dim=2).softmax(dim=-1)
            local = torch.einsum("bks,bcs->bkc", attention, features.flatten(start_dim=2))
            factors = None
            if self.factor_heads is not None:
                factors = torch.cat([head(local[:, k]) for k, head in enumerate(self.factor_heads)], dim=-1)
            if self.variant == "C6":
                logits = factors
            else:
                descriptors = [local[:, 0], local[:, 1]]
                if self.variant != "C8":
                    descriptors.insert(0, global_features)
                logits = self.classifier(torch.cat(descriptors, dim=-1))
                if self.variant in ("C7", "C8"):
                    aux = factors
            attention = attention.reshape(features.shape[0], 2, *features.shape[-2:])
        return {"logits": logits, "aux": aux, "attention": attention}

    def probabilities(self, outputs, prior=None, tau_prior=0.0):
        return probabilities(outputs, self.variant, prior=prior, tau_prior=tau_prior)

    def loss(self, outputs, targets, aux_weight=None):
        return loss(outputs, targets, self.variant,
                    self.aux_weight if aux_weight is None else aux_weight)

    compute_loss = loss


def make_model(variant: str = "C7", pretrained: bool = True, **kwargs) -> Stage2Classifier:
    """Construct a model; pretrained=True may download weights when called."""
    return Stage2Classifier(variant, pretrained=pretrained, **kwargs)


create_model = make_model


def synthetic_self_test() -> dict[str, Any]:
    """Exercise all heads and gradients using an injected tiny CPU backbone."""
    torch.manual_seed(17)
    results = {}
    targets = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    for variant in VARIANTS:
        backbone = nn.Sequential(nn.Conv2d(3, 8, kernel_size=3, padding=1), nn.GELU())
        model = Stage2Classifier(variant, backbone=backbone, feature_dim=8)
        outputs = model(torch.randn(4, 3, 9, 11))
        q = probabilities(outputs, variant)
        objective = loss(outputs, targets, variant)
        assert q.shape == (4, 4) and torch.isfinite(q).all()
        assert torch.all(q >= 0) and torch.allclose(q.sum(-1), torch.ones(4), atol=1e-6)
        assert torch.isfinite(objective)
        a = outputs["attention"]
        if a is not None:
            assert torch.allclose(a.flatten(2).sum(-1), torch.ones(a.shape[:2]), atol=1e-6)
        objective.backward()
        assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                   for parameter in model.parameters())
        corrected = probabilities(outputs, variant, prior=[0.25]*4, tau_prior=0.5)
        assert torch.allclose(corrected, q, atol=1e-6)
        results[variant] = {"logits": list(outputs["logits"].shape), "loss": float(objective.detach())}
    expected_bits = torch.tensor([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    assert torch.equal(factor_targets(targets), expected_bits)
    assert torch.allclose(probabilities(torch.zeros(1, 2), "C6"), torch.full((1, 4), 0.25))
    assert torch.allclose(probabilities(torch.zeros(1, 3), "C3"), torch.tensor([[0.125, 7/24, 7/24, 7/24]]))
    # Verify single-head CSRA against the defining formula on deterministic maps.
    csra = CSRAHead(2, temperature=1.0, lam=0.25)
    f = torch.tensor([[[[1., 2.], [3., 4.]], [[-1., 0.], [1., 2.]]]])
    z, a = csra(f)
    score = F.conv2d(f, F.normalize(csra.weight, dim=1)).flatten(2)
    assert torch.allclose(z, score.mean(-1) + 0.25*(score*score.softmax(-1)).sum(-1))
    return {"status": "passed", "synthetic_only": True, "variants": results}


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(synthetic_self_test(), indent=2))
    else:
        parser.print_help()

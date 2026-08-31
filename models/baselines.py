"""Supervised and semi-supervised regression baselines used in the paper."""

import copy

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.data import Batch

from models.bn_controler import Bn_Controller
from models.matrank import MatRankBackbone, strong_transform, weak_transform
from ocpmodels.common.registry import registry
from utils.data2pymatgen import (
    pymatgen_to_torch_geometric,
    torch_geometric_to_pymatgen,
)


def _backbone_args(
    num_atoms,
    bond_feat_dim,
    num_targets,
    use_pbc,
    otf_graph,
    regress_forces,
    pretrain,
    ckpt_path,
    freeze_nblock,
    graph_encoder,
    graph_encoder_args,
    desc_layers,
    desc_hidden_dim,
    cross_modal_args,
):
    return (
        num_atoms,
        bond_feat_dim,
        num_targets,
        use_pbc,
        otf_graph,
        regress_forces,
        pretrain,
        ckpt_path,
        freeze_nblock,
        graph_encoder,
        graph_encoder_args,
        desc_layers,
        desc_hidden_dim,
        cross_modal_args,
    )


def _make_view_batch(data, transform, device):
    views = []
    for graph in data.to_data_list():
        structure = torch_geometric_to_pymatgen(graph)
        views.append(pymatgen_to_torch_geometric(transform(structure)))
    return Batch.from_data_list(views).to(device)


class RegressionBaseline(nn.Module):
    """Common graph regressor used by all released baselines."""

    def __init__(
        self,
        num_atoms,
        bond_feat_dim,
        num_targets,
        use_pbc=True,
        otf_graph=True,
        regress_forces=False,
        pretrain=False,
        ckpt_path=None,
        freeze_nblock=0,
        graph_encoder="adsgt",
        graph_encoder_args=None,
        desc_layers=1,
        desc_hidden_dim=128,
        cross_modal_args=None,
    ):
        super().__init__()
        args = _backbone_args(
            num_atoms,
            bond_feat_dim,
            num_targets,
            use_pbc,
            otf_graph,
            regress_forces,
            pretrain,
            ckpt_path,
            freeze_nblock,
            graph_encoder,
            graph_encoder_args,
            desc_layers,
            desc_hidden_dim,
            cross_modal_args,
        )
        self.backbone = MatRankBackbone(*args)
        self.use_pbc = self.backbone.use_pbc
        self.otf_graph = self.backbone.otf_graph
        self.regress_forces = self.backbone.regress_forces
        self.bn_controller = Bn_Controller()

    def forward(self, data, ulb_data=None, **kwargs):
        return self.backbone(data)

    @property
    def num_params(self):
        return sum(parameter.numel() for parameter in self.parameters())


@registry.register_model("supervised")
class Supervised(RegressionBaseline):
    """Labeled-only regressor with the same backbone and optimization setup."""


@registry.register_model("pimodel")
class PiModel(RegressionBaseline):
    """Pi Model regression using consistency between two weak views."""

    def forward(self, data, ulb_data=None, **kwargs):
        prediction = self.backbone(data)
        if not self.training or ulb_data is None:
            return prediction

        view_1 = _make_view_batch(ulb_data, weak_transform, data.pos.device)
        view_2 = _make_view_batch(ulb_data, weak_transform, data.pos.device)
        self.bn_controller.freeze_bn(self.backbone)
        prediction_1 = self.backbone(view_1)
        prediction_2 = self.backbone(view_2)
        self.bn_controller.unfreeze_bn(self.backbone)
        return prediction, prediction_1, prediction_2


@registry.register_model("meanteacher")
class MeanTeacher(RegressionBaseline):
    """EMA teacher on weak views supervising a strongly augmented student."""

    def __init__(
        self,
        *args,
        ema_decay_min=0.99,
        ema_decay_max=0.999,
        ema_warmup_epochs=6.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.teacher = copy.deepcopy(self.backbone)
        self.teacher.requires_grad_(False)
        self.teacher.eval()
        self.ema_decay_min = ema_decay_min
        self.ema_decay_max = ema_decay_max
        self.ema_warmup_epochs = ema_warmup_epochs

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    def _ema_decay(self, epoch):
        progress = min(max(float(epoch), 0.0) / self.ema_warmup_epochs, 1.0)
        return self.ema_decay_min + progress * (
            self.ema_decay_max - self.ema_decay_min
        )

    @torch.no_grad()
    def _update_teacher(self, decay):
        for student, teacher in zip(
            self.backbone.parameters(), self.teacher.parameters()
        ):
            teacher.mul_(decay).add_(student, alpha=1.0 - decay)
        for student, teacher in zip(self.backbone.buffers(), self.teacher.buffers()):
            teacher.copy_(student)

    def forward(self, data, ulb_data=None, **kwargs):
        if not self.training:
            return self.teacher(data)

        prediction = self.backbone(data)
        if ulb_data is None:
            return prediction

        self._update_teacher(self._ema_decay(kwargs.get("epoch", 0.0)))
        weak_view = _make_view_batch(ulb_data, weak_transform, data.pos.device)
        strong_view = _make_view_batch(ulb_data, strong_transform, data.pos.device)
        self.bn_controller.freeze_bn(self.backbone)
        student_prediction = self.backbone(strong_view)
        self.bn_controller.unfreeze_bn(self.backbone)
        with torch.no_grad():
            teacher_prediction = self.teacher(weak_view)
        return prediction, student_prediction, teacher_prediction


@registry.register_model("mixmatch")
class MixMatch(RegressionBaseline):
    """Regression MixMatch with two-view pseudo-target averaging and MixUp."""

    def __init__(self, *args, mixup_alpha=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.mixup_alpha = mixup_alpha

    def _mixup(self, features, targets):
        if self.mixup_alpha <= 0:
            return features, targets
        concentration = torch.tensor(
            self.mixup_alpha, device=features.device, dtype=features.dtype
        )
        mix = torch.distributions.Beta(concentration, concentration).sample()
        mix = torch.maximum(mix, 1.0 - mix)
        permutation = torch.randperm(features.shape[0], device=features.device)
        mixed_features = mix * features + (1.0 - mix) * features[permutation]
        mixed_targets = mix * targets + (1.0 - mix) * targets[permutation]
        return mixed_features, mixed_targets

    def forward(self, data, ulb_data=None, **kwargs):
        prediction = self.backbone(data)
        if not self.training or ulb_data is None:
            return prediction

        view_1 = _make_view_batch(ulb_data, weak_transform, data.pos.device)
        view_2 = _make_view_batch(ulb_data, weak_transform, data.pos.device)
        with torch.no_grad():
            self.bn_controller.freeze_bn(self.backbone)
            features_1 = self.backbone(view_1, only_feat=True)
            features_2 = self.backbone(view_2, only_feat=True)
            pseudo_target = 0.5 * (
                self.backbone(features_1, only_fc=True)
                + self.backbone(features_2, only_fc=True)
            )
            self.bn_controller.unfreeze_bn(self.backbone)

        features = torch.cat((features_1, features_2), dim=0)
        targets = torch.cat((pseudo_target, pseudo_target), dim=0)
        mixed_features, mixed_targets = self._mixup(features, targets)
        mixed_prediction = self.backbone(mixed_features, only_fc=True)
        return prediction, mixed_prediction, mixed_targets.detach()


@registry.register_model("rda")
class RDA(RegressionBaseline):
    """Regression distribution alignment using labeled-target quantiles."""

    def __init__(self, *args, rda_refine_interval=1024, **kwargs):
        super().__init__(*args, **kwargs)
        self.rda_refine_interval = rda_refine_interval
        self.register_buffer("rda_labeled_targets", torch.empty(0))
        self.register_buffer("rda_pseudo_raw", torch.empty(0))
        self.register_buffer("rda_pseudo_refined", torch.empty(0))

    def initialize_rda(self, train_unlabeled_size, labeled_targets):
        device = next(self.parameters()).device
        self.rda_labeled_targets = torch.sort(
            labeled_targets.detach().flatten().to(device)
        ).values
        self.rda_pseudo_raw = torch.ones(train_unlabeled_size, device=device)
        self.rda_pseudo_refined = torch.ones(train_unlabeled_size, device=device)

    @torch.no_grad()
    def _align_distribution(self):
        if self.rda_pseudo_raw.numel() == 0 or self.rda_labeled_targets.numel() == 0:
            return
        quantiles = torch.linspace(
            0.0, 1.0, self.rda_pseudo_raw.numel(), device=self.rda_pseudo_raw.device
        )
        aligned = torch.quantile(self.rda_labeled_targets, quantiles)
        order = torch.argsort(self.rda_pseudo_raw)
        self.rda_pseudo_refined[order] = aligned

    def forward(self, data, ulb_data=None, **kwargs):
        prediction = self.backbone(data)
        if not self.training or ulb_data is None:
            return prediction
        if self.rda_pseudo_raw.numel() == 0:
            raise RuntimeError("RDA must be initialized from the training dataset")

        weak_view = _make_view_batch(ulb_data, weak_transform, data.pos.device)
        self.bn_controller.freeze_bn(self.backbone)
        weak_prediction = self.backbone(weak_view)
        self.bn_controller.unfreeze_bn(self.backbone)

        indices = ulb_data.mat_index.long().flatten().to(self.rda_pseudo_raw.device)
        if torch.any(indices < 0) or torch.any(indices >= self.rda_pseudo_raw.numel()):
            raise IndexError("Unlabeled mat_index is outside the RDA pool")
        with torch.no_grad():
            self.rda_pseudo_raw[indices] = weak_prediction.detach()
            step = int(kwargs.get("step", 0))
            if step > 0 and step % self.rda_refine_interval == 0:
                self._align_distribution()
            if float(kwargs.get("epoch", 0.0)) > 0.0:
                pseudo_target = self.rda_pseudo_refined[indices]
            else:
                pseudo_target = weak_prediction.detach()
        return prediction, weak_prediction, pseudo_target


def _rank_normalized(sequence):
    return (torch.argsort(torch.argsort(sequence, dim=1), dim=1) + 1).float() / (
        sequence.shape[1]
    )


class _DifferentiableRank(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sequence, regularization):
        rank = _rank_normalized(sequence)
        ctx.regularization = regularization
        ctx.save_for_backward(sequence, rank)
        return rank

    @staticmethod
    def backward(ctx, gradient):
        sequence, rank = ctx.saved_tensors
        perturbed = sequence + ctx.regularization * gradient
        perturbed_rank = _rank_normalized(perturbed)
        return -(rank - perturbed_rank) / (ctx.regularization + 1e-8), None


@torch.no_grad()
def _spectral_pseudo_rank(features):
    count = features.shape[0]
    if count < 2:
        return torch.zeros(count, device=features.device, dtype=torch.long)
    normalized = F.normalize(features, dim=1)
    similarity = normalized @ normalized.t()
    laplacian = torch.diag(similarity.sum(dim=1)) - similarity

    contrast = torch.eye(count, device=features.device, dtype=features.dtype)[:, :-1]
    contrast[-1] = -1.0
    basis = torch.linalg.qr(contrast, mode="reduced").Q
    projected = basis.t() @ laplacian @ basis
    _, vectors = torch.linalg.eigh(projected)
    score = basis @ vectors[:, 0]
    if torch.dot(score, similarity.sum(dim=1)) < 0:
        score = -score
    return torch.argsort(torch.argsort(score))


def clss_rank_losses(features, predictions, regularization=2.0):
    """CLSS feature-rank and prediction-rank consistency objectives."""
    count = features.shape[0]
    if count < 2:
        zero = features.sum() * 0.0
        return zero, zero

    pseudo_rank = _spectral_pseudo_rank(features)
    feature_similarity = F.normalize(features, dim=1) @ F.normalize(
        features, dim=1
    ).t()
    prediction_similarity = -torch.abs(
        predictions.flatten().unsqueeze(1) - predictions.flatten().unsqueeze(0)
    )

    feature_loss = features.new_zeros(())
    prediction_loss = predictions.new_zeros(())
    for index in range(count):
        target = _rank_normalized(
            -torch.abs(pseudo_rank[index] - pseudo_rank).float().unsqueeze(0)
        )
        feature_rank = _DifferentiableRank.apply(
            feature_similarity[index].unsqueeze(0), regularization
        )
        prediction_rank = _DifferentiableRank.apply(
            prediction_similarity[index].unsqueeze(0), regularization
        )
        feature_loss = feature_loss + F.mse_loss(feature_rank, target)
        prediction_loss = prediction_loss + F.mse_loss(prediction_rank, target)
    return feature_loss, prediction_loss


@registry.register_model("clss")
class CLSS(RegressionBaseline):
    """Consistency learning with spectral ordering of unlabeled features."""

    def forward(self, data, ulb_data=None, **kwargs):
        prediction = self.backbone(data)
        if not self.training or ulb_data is None:
            return prediction

        weak_view = _make_view_batch(ulb_data, weak_transform, data.pos.device)
        unlabeled_features = self.backbone(weak_view, only_feat=True)
        unlabeled_prediction = self.backbone(unlabeled_features, only_fc=True)
        return prediction, unlabeled_prediction, unlabeled_features

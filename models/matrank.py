import os
import random

import torch
from torch import nn
import torch.nn.functional as F
from torch_scatter import scatter
from torch_geometric.nn import MLP
from torch_geometric.data import Batch

from ocpmodels.common.registry import registry
from models.encoders import get_encoder_class
from models.dense import Dense
from utils.transform import (
    PerturbStructureTransformation,
    RemoveSitesTransformation,
    SupercellTransformation,
)
from utils.data2pymatgen import (
    pymatgen_to_torch_geometric,
    torch_geometric_to_pymatgen,
)
from models.bn_controler import Bn_Controller
from utils.cls_consistency import ClsConsistencyLoss
from utils.cross_entropy import CELoss


def _matrank_env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return float(value)


def _matrank_env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return int(value)


def get_graph_encoder(name, kwargs):
    return get_encoder_class(name)(**kwargs)


def init_weights(m):
    if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="leaky_relu")
    elif isinstance(m, nn.BatchNorm2d):
        m.weight.data.fill_(1)
        m.bias.data.zero_()
    elif isinstance(m, nn.Linear):
        nn.init.xavier_normal_(m.weight.data)
        m.bias.data.zero_()


class ComposeTransformations:
    def __init__(self, transformations):
        self.transformations = transformations

    def __call__(self, structure):
        for transform in self.transformations:
            structure = transform.apply_transformation(structure)
        if random.random() < 0.3:
            if len(structure.sites) > 4:
                structure = RemoveSitesTransformation([0]).apply_transformation(
                    structure
                )
        return structure


weak_transform = ComposeTransformations(
    [PerturbStructureTransformation(distance=0.1, min_distance=0.01)]
)

strong_transform = ComposeTransformations(
    [
        PerturbStructureTransformation(distance=0.25, min_distance=0.05),
        SupercellTransformation(scaling_matrix=((2, 0, 0), (0, 1, 0), (0, 0, 1))),
    ]
)


class MatRankBackbone(nn.Module):
    def __init__(
        self,
        num_atoms,  # not used
        bond_feat_dim,  # not used
        num_targets,
        use_pbc: bool = True,
        otf_graph: bool = True,
        regress_forces: bool = False,
        pretrain: bool = False,
        ckpt_path: str = None,
        freeze_nblock: int = 0,
        graph_encoder: str = "adsgt",
        graph_encoder_args: dict = None,
        desc_layers: int = 1,
        desc_hidden_dim: int = 128,
        cross_modal_args: dict = None,
    ):
        super().__init__()

        self.use_pbc = True
        self.otf_graph = True
        self.regress_forces = False
        self.desc_hidden_dim = desc_hidden_dim
        self.graph_encoder = get_graph_encoder(graph_encoder, graph_encoder_args)

        self.vector_encoder = MLP(
            in_channels=208,
            hidden_channels=desc_hidden_dim,
            out_channels=desc_hidden_dim,
            num_layers=desc_layers,
        )

        if "hidden_dim" in cross_modal_args.keys():
            hidden_dim = cross_modal_args["hidden_dim"]
        else:
            hidden_dim = cross_modal_args["node_emb_dim"]
        self.fitting_mlp = [
            Dense(
                hidden_dim,
                hidden_dim,
                activation="silu",
                bias=True,
            )
            for _ in range(4)
        ]
        self.fitting_mlp.append(
            Dense(
                hidden_dim,
                cross_modal_args["out_channels"],
                activation=None,
                bias=False,
            )
        )
        self.fitting_mlp = nn.Sequential(*self.fitting_mlp)
        if pretrain:
            raise NotImplementedError(
                "External backbone checkpoints are not part of this anonymous package."
            )

        self.bn_controller = Bn_Controller()

    def forward(self, x, only_fc=False, only_feat=False):
        if only_fc:
            return self.fitting_mlp(x).squeeze(-1)
        if only_feat:
            node_emb = self.graph_encoder(x)
            graph_emb = scatter(node_emb, x.batch, dim=0, reduce="mean")
            return graph_emb
        node_emb = self.graph_encoder(x)
        graph_emb = scatter(node_emb, x.batch, dim=0, reduce="mean")
        energy = self.fitting_mlp(graph_emb).squeeze(-1)
        return energy


class MatRankHead(nn.Module):
    """Shared property regressor and auxiliary pairwise-ranking head."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.num_features = backbone.desc_hidden_dim

        self.arc_classifier = nn.Linear(self.num_features, 2)
        self.arc_classifier.apply(init_weights)

    def forward(self, x, use_arc=False, targets=None, **kwargs):
        if not use_arc:
            return self.backbone(x, **kwargs)
        feat = self.backbone(x, only_feat=True)
        logits = self.backbone(feat, only_fc=True)
        logits_arc = self.arc_classifier(feat)
        logits_mat, targets_mat = self.compute_rank_logits(logits_arc, targets)
        return {
            "logits": logits,
            "logits_arc": logits_mat,
            "feat": feat,
            "targets_arc": targets_mat,
        }

    def compute_rank_logits(self, logits, targets=None):
        logits_mat = logits.unsqueeze(dim=0) - logits.unsqueeze(dim=1)
        logits_mat = logits_mat.flatten(0, 1)
        if targets is not None:
            targets_mat = (
                1 + torch.sign(targets.unsqueeze(dim=0) - targets.unsqueeze(dim=1))
            ) / 2
            targets_mat = targets_mat.flatten(0, 1)
            targets_onehot = torch.zeros((targets_mat.shape[0], 2)).to(
                targets_mat.device
            )
            targets_onehot[:, 0] = targets_mat
            targets_onehot[:, 1] = 1 - targets_mat
            return logits_mat, targets_onehot
        return logits_mat, None


class MatRankBase(nn.Module):
    """Shared initialization and EMA utilities for MatRank variants."""

    def __init__(
        self,
        num_atoms,  # not used
        bond_feat_dim,  # not used
        num_targets,
        use_pbc: bool = True,
        otf_graph: bool = True,
        regress_forces: bool = False,
        pretrain: bool = False,
        ckpt_path: str = None,
        freeze_nblock: int = 0,
        graph_encoder: str = "adsgt",
        graph_encoder_args: dict = None,
        desc_layers: int = 1,
        desc_hidden_dim: int = 128,
        cross_modal_args: dict = None,
    ):
        super().__init__()
        self.use_pbc = True
        self.otf_graph = True
        self.regress_forces = False
        self._init_hyperparameters()

        backbone_args = (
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
        self.backbone = MatRankBackbone(*backbone_args)
        self.model = MatRankHead(self.backbone)

        self.ema_model_1 = MatRankBackbone(*backbone_args)
        self.ema_model = MatRankHead(self.ema_model_1)
        self.ema_model.load_state_dict(
            self.check_prefix_state_dict(self.model.state_dict())
        )

        self.idx_ulb = None
        self.cls_consistency_loss = ClsConsistencyLoss()
        self.ce_loss = CELoss()
        self.bn_controller = Bn_Controller()
        self.ema_decay_min = 0.99
        self.ema_decay_max = 0.999
        self.warmup_epochs = 4
        self.current_epoch = 0
        self.backup = {}
        self.shadow = {}

    def _init_hyperparameters(
        self,
        arc_ulb_loss_ratio=1,
        arc_loss_ratio=0.2,
        T=0.5,
        p_cutoff=0.95,
        hard_label=True,
    ):
        self.arc_ulb_loss_ratio = arc_ulb_loss_ratio
        self.arc_loss_ratio = arc_loss_ratio
        self.T = T
        self.p_cutoff = p_cutoff
        self.use_hard_label = hard_label

    def check_prefix_state_dict(self, state_dict):
        """Remove data-parallel prefixes before copying student weights."""
        new_state_dict = dict()
        for key, item in state_dict.items():
            if key.startswith("module"):
                new_key = ".".join(key.split(".")[1:])
            else:
                new_key = key
            new_state_dict[new_key] = item
        return new_state_dict

    @torch.no_grad()
    def smooth_targets(self, logits, targets, smoothing=0.1):
        true_dist = torch.zeros_like(logits)
        true_dist.fill_(smoothing / (logits.shape[-1] - 1))
        true_dist.scatter_(1, targets.data.unsqueeze(1), (1 - smoothing))
        return true_dist

    @torch.no_grad()
    def gen_ulb_targets(
        self,
        logits,
        use_hard_label=True,
        T=1.0,
        softmax=True,
        label_smoothing=0.0,
    ):
        logits = logits.detach()
        if use_hard_label:
            pseudo_label = torch.argmax(logits, dim=-1)
            if label_smoothing:
                pseudo_label = self.smooth_targets(
                    logits, pseudo_label, label_smoothing
                )
            return pseudo_label

        if softmax:
            pseudo_label = self.compute_prob(logits / T)
        else:
            pseudo_label = logits
        return pseudo_label

    def compute_prob(self, logits):
        return torch.softmax(logits, dim=-1)

    @torch.no_grad()
    def masking(self, logits_x_ulb, softmax_x_ulb=True, *args, **kwargs):
        if softmax_x_ulb:
            probs_x_ulb = self.compute_prob(logits_x_ulb.detach())
        else:
            probs_x_ulb = logits_x_ulb.detach()
        max_probs, _ = torch.max(probs_x_ulb, dim=-1)
        mask = max_probs.ge(self.p_cutoff).to(max_probs.dtype)
        return mask

    def _compute_alpha(self):
        e = min(self.current_epoch, self.warmup_epochs)
        frac = e / float(self.warmup_epochs)
        return self.ema_decay_min + frac * (self.ema_decay_max - self.ema_decay_min)

    @torch.no_grad()
    def update_ema(self, alpha: float):
        for sp, tp in zip(self.model.parameters(), self.ema_model.parameters()):
            tp.data.mul_(alpha).add_(sp.data * (1.0 - alpha))
        for name, param in self.ema_model.named_parameters():
            self.shadow[name] = param.data

    def _ensure_shadow(self):
        if self.shadow:
            return
        for name, param in self.ema_model.named_parameters():
            self.shadow[name] = param.data

    def apply_shadow(self):
        self._ensure_shadow()
        for name, param in self.model.named_parameters():
            if name not in self.shadow:
                continue
            self.backup[name] = param.data
            param.data = self.shadow[name]

    def restore(self):
        for name, param in self.model.named_parameters():
            if name in self.backup:
                param.data = self.backup[name]
        self.backup = {}

    @property
    def num_params(self):
        return sum(p.numel() for p in self.parameters())


@registry.register_model("matrank")
class MatRank(MatRankBase):
    """Reliability-weighted semi-supervised regression with ranking signals."""

    def forward(self, data, ulb_data=None, **kwargs):
        x_lb = data
        y_lb = data.y_relaxed

        if not self.training:
            self.apply_shadow()
            energy = self.ema_model(x_lb, use_arc=False)
            self.restore()
            return energy

        if "epoch" in kwargs:
            self.current_epoch = kwargs["epoch"]

        alpha = self._compute_alpha()
        self.update_ema(alpha)

        if ulb_data is None:
            outs_x_lb = self.model(x_lb, use_arc=True, targets=y_lb)
            energy = outs_x_lb["logits"]
            arc_sup_loss = self.ce_loss(
                outs_x_lb["logits_arc"], outs_x_lb["targets_arc"], reduction="mean"
            )
            return energy, arc_sup_loss

        self.idx_ulb = ulb_data.mat_index
        device = data.pos.device

        w1_list, s1_list = [], []
        for idx in range(len(ulb_data)):
            struct = torch_geometric_to_pymatgen(ulb_data[idx])
            w1_list.append(pymatgen_to_torch_geometric(weak_transform(struct)))
            s1_list.append(pymatgen_to_torch_geometric(strong_transform(struct)))
        x_ulb_w = Batch.from_data_list(w1_list).to(device)
        x_ulb_s = Batch.from_data_list(s1_list).to(device)

        outs_x_lb = self.model(x_lb, use_arc=True, targets=y_lb)
        energy = outs_x_lb["logits"]
        feat_lb = outs_x_lb["feat"]
        arc_sup_loss = self.ce_loss(
            outs_x_lb["logits_arc"], outs_x_lb["targets_arc"], reduction="mean"
        )

        self.bn_controller.freeze_bn(self.model)
        outs_ulb_w = self.model(x_ulb_w, use_arc=True)
        feat_ulb_w = outs_ulb_w["feat"]
        pred_ulb_w = outs_ulb_w["logits"]
        logits_arc_ulb_w = outs_ulb_w["logits_arc"]
        probs_arc_ulb_w = self.compute_prob(logits_arc_ulb_w.detach())

        outs_ulb_s = self.model(x_ulb_s, use_arc=True)
        pred_ulb_s = outs_ulb_s["logits"]
        logits_arc_ulb_s = outs_ulb_s["logits_arc"]
        self.bn_controller.unfreeze_bn(self.model)

        arc_cutoff = _matrank_env_float("MATRANK_P_CUTOFF", self.p_cutoff)
        max_arc_probs, _ = torch.max(probs_arc_ulb_w.detach(), dim=-1)
        arc_mask = max_arc_probs.ge(arc_cutoff).to(max_arc_probs.dtype)
        arc_pseudo_label = self.gen_ulb_targets(
            logits=probs_arc_ulb_w,
            use_hard_label=self.use_hard_label,
            T=self.T,
            softmax=False,
        )
        arc_unsup_loss = self.cls_consistency_loss(
            logits_arc_ulb_s, arc_pseudo_label, "ce", mask=arc_mask
        )

        k_anchor = min(_matrank_env_int("MATRANK_K_ANCHOR", 3), feat_lb.shape[0])
        feat_lb_norm = F.normalize(feat_lb.detach(), dim=1)
        feat_ulb_norm = F.normalize(feat_ulb_w.detach(), dim=1)
        sim = torch.mm(feat_ulb_norm, feat_lb_norm.t())
        topk_sim, topk_idx = sim.topk(k_anchor, dim=1)
        anchor_tau = _matrank_env_float("MATRANK_TAU_ANCHOR", 0.1)
        topk_weights = torch.softmax(topk_sim / anchor_tau, dim=1)
        topk_labels = y_lb[topk_idx]
        pseudo_labels_raw = (topk_weights * topk_labels).sum(dim=1)

        if k_anchor > 1:
            sharpness = topk_sim[:, 0] - topk_sim[:, -1]
            anchor_sharpness = _matrank_env_float("MATRANK_ANCHOR_SHARPNESS", 5.0)
            anchor_conf = torch.sigmoid(anchor_sharpness * sharpness).detach()
        else:
            anchor_conf = torch.ones(topk_sim.shape[0], device=device)

        k_smooth = min(2, feat_ulb_w.shape[0] - 1)
        if k_smooth > 0:
            sim_ulb = torch.mm(feat_ulb_norm, feat_ulb_norm.t())
            sim_ulb.fill_diagonal_(-1e9)
            topk_sim_ulb, topk_idx_ulb = sim_ulb.topk(k_smooth, dim=1)
            topk_w_ulb = torch.softmax(topk_sim_ulb / 0.1, dim=1)
            neighbor_preds = pred_ulb_w[topk_idx_ulb].detach()
            smooth_target = (topk_w_ulb * neighbor_preds).sum(dim=1)
            smooth_loss = F.smooth_l1_loss(pred_ulb_w, smooth_target)
        else:
            smooth_loss = torch.tensor(0.0, device=device)

        return energy, (
            arc_sup_loss,
            arc_unsup_loss,
            pred_ulb_w,
            pred_ulb_s,
            pseudo_labels_raw,
            anchor_conf,
            smooth_loss,
        )


@registry.register_model("matrank_abl_no_anchor")
class MatRankAblationNoAnchor(MatRank):
    """MatRank ablation: remove labeled-anchor continuous pseudo-labeling."""

    pass


@registry.register_model("matrank_abl_no_cross_rank")
class MatRankAblationNoCrossRank(MatRank):
    """MatRank ablation: remove labeled-unlabeled cross-set ranking."""

    pass


@registry.register_model("matrank_abl_no_smooth")
class MatRankAblationNoSmooth(MatRank):
    """MatRank ablation: remove feature-space smoothness."""

    pass


@registry.register_model("matrank_abl_no_lbl_rank")
class MatRankAblationNoLabelRank(MatRank):
    """MatRank ablation: remove labeled-batch rank preservation."""

    pass

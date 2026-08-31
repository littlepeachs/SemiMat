import os
import random
import logging
import math
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch_geometric.data import Batch

from ocpmodels.common import distutils
from ocpmodels.common.registry import registry
from ocpmodels.common.data_parallel import ParallelCollater
from ocpmodels.modules.scaling.util import ensure_fitted
from ocpmodels.modules.normalizer import Normalizer
from ocpmodels.trainers.energy_trainer import EnergyTrainer
from utils.sampler import DistributedSampler
from utils.matrank_schedule import unlabeled_loss_weight
from utils.protocol import assert_training_is_test_free, should_load_test


def _normalized_target(batch_list, normalizer):
    return normalizer.norm(batch_list.y_relaxed)


def _consistency_loss(prediction, target):
    return F.mse_loss(prediction, target.detach())


def _sigmoid_rampup(epoch, rampup_epochs):
    progress = min(max(float(epoch or 0.0) / rampup_epochs, 0.0), 1.0)
    return math.exp(-5.0 * (1.0 - progress) ** 2)


def _compute_supervised_loss(out, batch_list, normalizer, loss_fn, epoch=None):
    return loss_fn(out, _normalized_target(batch_list, normalizer))


def _compute_pi_loss(out, batch_list, normalizer, loss_fn, epoch=None):
    if not isinstance(out, tuple):
        return _compute_supervised_loss(out, batch_list, normalizer, loss_fn, epoch)
    supervised = loss_fn(out[0], _normalized_target(batch_list, normalizer))
    consistency = _consistency_loss(out[1], out[2])
    return supervised + _sigmoid_rampup(epoch, 10.0) * consistency


def _compute_mean_teacher_loss(out, batch_list, normalizer, loss_fn, epoch=None):
    return _compute_pi_loss(out, batch_list, normalizer, loss_fn, epoch)


def _compute_mixmatch_loss(out, batch_list, normalizer, loss_fn, epoch=None):
    if not isinstance(out, tuple):
        return _compute_supervised_loss(out, batch_list, normalizer, loss_fn, epoch)
    supervised = loss_fn(out[0], _normalized_target(batch_list, normalizer))
    consistency = _consistency_loss(out[1], out[2])
    weight = min(max(float(epoch or 0.0) / 4.0, 0.0) * 0.1, 0.1)
    return supervised + weight * consistency


def _compute_rda_loss(out, batch_list, normalizer, loss_fn, epoch=None):
    if not isinstance(out, tuple):
        return _compute_supervised_loss(out, batch_list, normalizer, loss_fn, epoch)
    supervised = loss_fn(out[0], _normalized_target(batch_list, normalizer))
    consistency = _consistency_loss(out[1], out[2])
    weight = min(max(float(epoch or 0.0) / 4.0, 0.0), 1.0)
    return supervised + weight * consistency


def _compute_clss_loss(out, batch_list, normalizer, loss_fn, epoch=None):
    if not isinstance(out, tuple):
        return _compute_supervised_loss(out, batch_list, normalizer, loss_fn, epoch)
    from models.baselines import clss_rank_losses

    supervised = loss_fn(out[0], _normalized_target(batch_list, normalizer))
    feature_rank, prediction_rank = clss_rank_losses(out[2], out[1])
    auxiliary = 0.02 * feature_rank + 0.1 * prediction_rank
    weight = min(max(float(epoch or 0.0) / 4.0, 0.0) * 0.2, 0.2)
    total = supervised + weight * auxiliary
    return total if torch.isfinite(total) else supervised


def _matrank_env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return float(value)


def collate_fn(data_list):
    if hasattr(data_list[0], "mat_index"):
        index_list = torch.tensor(
            [int(data.mat_index) for data in data_list], dtype=torch.long
        )

    data_batch = Batch.from_data_list(data_list)
    if hasattr(data_batch, "mat_index"):
        data_batch.mat_index = index_list
    if data_batch.y is not None:
        data_batch.y_relaxed = data_batch.y.clone()
    return data_batch


def _current_unlabeled_weight(epoch):
    return unlabeled_loss_weight(
        epoch,
        initial=_matrank_env_float("MATRANK_LAMBDA_U_INITIAL", 0.10),
        maximum=_matrank_env_float("MATRANK_LAMBDA_U_MAX", 0.38),
        warmup_epochs=_matrank_env_float("MATRANK_WARMUP_EPOCHS", 6.0),
    )


def _compute_matrank_loss(out, batch_list, normalizer, loss_fn, epoch=None):
    """Compute the complete MatRank objective described in the paper."""
    ulb_loss_ratio = _current_unlabeled_weight(epoch)

    energy_target = batch_list.y_relaxed
    target_normed = normalizer.norm(energy_target)

    if not isinstance(out, tuple):
        return loss_fn(out, target_normed)

    sup_loss = loss_fn(out[0], target_normed)

    if not isinstance(out[1], tuple):
        return sup_loss + ulb_loss_ratio * out[1]

    (
        arc_sup_loss,
        arc_unsup_loss,
        pred_ulb_w,
        pred_ulb_s,
        pseudo_labels_raw,
        anchor_conf,
        smooth_loss,
    ) = out[1]

    pseudo_labels_normed = normalizer.norm(pseudo_labels_raw).detach()
    anchor_conf = anchor_conf.detach().clamp(min=0.0, max=1.0)

    weak_gap = (pred_ulb_w.detach() - pseudo_labels_normed).abs()
    agree_scale = _matrank_env_float("MATRANK_AGREE_SCALE", 0.50)
    reliability_exp = _matrank_env_float("MATRANK_RELIABILITY_EXP", 2.0)
    pred_agree = torch.exp(-weak_gap / agree_scale).detach().clamp(min=0.0, max=1.0)
    reliability = (anchor_conf * pred_agree.pow(reliability_exp)).clamp(
        min=0.0, max=1.0
    )

    weak_target = pred_ulb_w.detach()
    stable_target = (
        reliability * pseudo_labels_normed + (1.0 - reliability) * weak_target
    ).detach()
    if target_normed.numel() > 1:
        clamp_margin = _matrank_env_float("MATRANK_CLAMP_MARGIN", 0.5)
        stable_target = stable_target.clamp(
            min=target_normed.detach().min() - clamp_margin,
            max=target_normed.detach().max() + clamp_margin,
        )

    cons_elem = F.smooth_l1_loss(pred_ulb_s, stable_target, reduction="none", beta=0.5)
    cons_loss = (cons_elem * reliability).sum() / (reliability.sum() + 1e-8)

    weak_cons_elem = F.smooth_l1_loss(
        pred_ulb_w, stable_target, reduction="none", beta=0.5
    )
    weak_cons_loss = (weak_cons_elem * reliability).sum() / (reliability.sum() + 1e-8)

    target_diff = target_normed.detach().unsqueeze(1) - stable_target.unsqueeze(0)
    pred_diff = out[0].unsqueeze(1) - pred_ulb_s.unsqueeze(0)
    rank_gap = _matrank_env_float("MATRANK_RANK_GAP", 0.08)
    valid_pairs = target_diff.abs() > rank_gap
    target_sign = torch.sign(target_diff)
    pair_conf = reliability.unsqueeze(0) * valid_pairs.float()

    rank_margin = _matrank_env_float("MATRANK_RANK_MARGIN", 0.03)
    rank_elem = F.relu(rank_margin - target_sign * pred_diff)
    cross_rank_loss = (rank_elem * pair_conf).sum() / (pair_conf.sum() + 1e-8)

    lbl_target_diff = target_normed.detach().unsqueeze(
        0
    ) - target_normed.detach().unsqueeze(1)
    lbl_pred_diff = out[0].unsqueeze(0) - out[0].unsqueeze(1)
    lbl_valid = lbl_target_diff.abs() > 0.05
    lbl_sign = torch.sign(lbl_target_diff)
    lbl_rank_elem = F.relu(rank_margin - lbl_sign * lbl_pred_diff)
    lbl_rank_loss = (lbl_rank_elem * lbl_valid.float()).sum() / (
        lbl_valid.float().sum() + 1e-8
    )

    reliability_mean = reliability.detach().mean()
    arc_unsup_weight = (0.25 + 0.75 * (1.0 - reliability_mean)).clamp(0.25, 1.0)
    arc_loss = arc_sup_loss + arc_unsup_weight * arc_unsup_loss

    aux_scale = _matrank_env_float("MATRANK_AUX_WEIGHT_SCALE", 1.0)
    cross_weight = _matrank_env_float("MATRANK_CROSS_WEIGHT", 0.15) * aux_scale
    weak_weight = _matrank_env_float("MATRANK_WEAK_WEIGHT", 0.08) * aux_scale
    smooth_weight = _matrank_env_float("MATRANK_SMOOTH_WEIGHT", 0.04) * aux_scale
    label_rank_weight = (
        _matrank_env_float("MATRANK_LABEL_RANK_WEIGHT", 0.20) * aux_scale
    )

    unsup_loss = (
        cons_loss
        + cross_weight * cross_rank_loss
        + weak_weight * weak_cons_loss
        + smooth_weight * smooth_loss
        + label_rank_weight * lbl_rank_loss
    )
    total_loss = sup_loss + ulb_loss_ratio * (arc_loss + unsup_loss)
    if not torch.isfinite(total_loss):
        return sup_loss + ulb_loss_ratio * arc_sup_loss
    return total_loss


def _compute_matrank_ablation_loss(
    out,
    batch_list,
    normalizer,
    loss_fn,
    epoch=None,
    *,
    no_anchor=False,
    no_cross_rank=False,
    no_smooth=False,
    no_lbl_rank=False,
):
    """Compute one of the four reported single-component ablations."""
    ulb_loss_ratio = _current_unlabeled_weight(epoch)

    energy_target = batch_list.y_relaxed
    target_normed = normalizer.norm(energy_target)

    if not isinstance(out, tuple):
        return loss_fn(out, target_normed)

    sup_loss = loss_fn(out[0], target_normed)

    if not isinstance(out[1], tuple):
        return sup_loss + ulb_loss_ratio * out[1]

    (
        arc_sup_loss,
        arc_unsup_loss,
        pred_ulb_w,
        pred_ulb_s,
        pseudo_labels_raw,
        anchor_conf,
        smooth_loss,
    ) = out[1]

    pseudo_labels_normed = normalizer.norm(pseudo_labels_raw).detach()
    anchor_conf = anchor_conf.detach().clamp(min=0.0, max=1.0)

    weak_target = pred_ulb_w.detach()
    if no_anchor:
        reliability = torch.ones_like(weak_target).detach()
        stable_target = weak_target
    else:
        weak_gap = (weak_target - pseudo_labels_normed).abs()
        pred_agree = torch.exp(-weak_gap / 0.50).detach().clamp(min=0.0, max=1.0)
        reliability = (anchor_conf * pred_agree.pow(2)).clamp(min=0.0, max=1.0)
        stable_target = (
            reliability * pseudo_labels_normed + (1.0 - reliability) * weak_target
        ).detach()

    if target_normed.numel() > 1:
        stable_target = stable_target.clamp(
            min=target_normed.detach().min() - 0.5,
            max=target_normed.detach().max() + 0.5,
        )

    cons_elem = F.smooth_l1_loss(pred_ulb_s, stable_target, reduction="none", beta=0.5)
    cons_loss = (cons_elem * reliability).sum() / (reliability.sum() + 1e-8)

    weak_cons_elem = F.smooth_l1_loss(
        pred_ulb_w, stable_target, reduction="none", beta=0.5
    )
    weak_cons_loss = (weak_cons_elem * reliability).sum() / (reliability.sum() + 1e-8)

    target_diff = target_normed.detach().unsqueeze(1) - stable_target.unsqueeze(0)
    pred_diff = out[0].unsqueeze(1) - pred_ulb_s.unsqueeze(0)
    valid_pairs = target_diff.abs() > 0.08
    target_sign = torch.sign(target_diff)
    pair_conf = reliability.unsqueeze(0) * valid_pairs.float()

    rank_margin = 0.03
    rank_elem = F.relu(rank_margin - target_sign * pred_diff)
    cross_rank_loss = (rank_elem * pair_conf).sum() / (pair_conf.sum() + 1e-8)

    lbl_target_diff = target_normed.detach().unsqueeze(
        0
    ) - target_normed.detach().unsqueeze(1)
    lbl_pred_diff = out[0].unsqueeze(0) - out[0].unsqueeze(1)
    lbl_valid = lbl_target_diff.abs() > 0.05
    lbl_sign = torch.sign(lbl_target_diff)
    lbl_rank_elem = F.relu(rank_margin - lbl_sign * lbl_pred_diff)
    lbl_rank_loss = (lbl_rank_elem * lbl_valid.float()).sum() / (
        lbl_valid.float().sum() + 1e-8
    )

    reliability_mean = reliability.detach().mean()
    arc_unsup_weight = (0.25 + 0.75 * (1.0 - reliability_mean)).clamp(0.25, 1.0)
    arc_loss = arc_sup_loss + arc_unsup_weight * arc_unsup_loss

    unsup_loss = (
        cons_loss
        + (0.0 if no_cross_rank else 0.15) * cross_rank_loss
        + 0.08 * weak_cons_loss
        + (0.0 if no_smooth else 0.04) * smooth_loss
        + (0.0 if no_lbl_rank else 0.20) * lbl_rank_loss
    )
    total_loss = sup_loss + ulb_loss_ratio * (arc_loss + unsup_loss)
    if not torch.isfinite(total_loss):
        return sup_loss + ulb_loss_ratio * arc_sup_loss
    return total_loss


def _compute_matrank_abl_no_anchor_loss(
    out, batch_list, normalizer, loss_fn, epoch=None
):
    return _compute_matrank_ablation_loss(
        out, batch_list, normalizer, loss_fn, epoch, no_anchor=True
    )


def _compute_matrank_abl_no_cross_rank_loss(
    out, batch_list, normalizer, loss_fn, epoch=None
):
    return _compute_matrank_ablation_loss(
        out, batch_list, normalizer, loss_fn, epoch, no_cross_rank=True
    )


def _compute_matrank_abl_no_smooth_loss(
    out, batch_list, normalizer, loss_fn, epoch=None
):
    return _compute_matrank_ablation_loss(
        out, batch_list, normalizer, loss_fn, epoch, no_smooth=True
    )


def _compute_matrank_abl_no_lbl_rank_loss(
    out, batch_list, normalizer, loss_fn, epoch=None
):
    return _compute_matrank_ablation_loss(
        out, batch_list, normalizer, loss_fn, epoch, no_lbl_rank=True
    )


loss_fn_dict = {
    "supervised": _compute_supervised_loss,
    "pimodel": _compute_pi_loss,
    "meanteacher": _compute_mean_teacher_loss,
    "mixmatch": _compute_mixmatch_loss,
    "rda": _compute_rda_loss,
    "clss": _compute_clss_loss,
    "matrank": _compute_matrank_loss,
    "matrank_abl_no_anchor": _compute_matrank_abl_no_anchor_loss,
    "matrank_abl_no_cross_rank": _compute_matrank_abl_no_cross_rank_loss,
    "matrank_abl_no_smooth": _compute_matrank_abl_no_smooth_loss,
    "matrank_abl_no_lbl_rank": _compute_matrank_abl_no_lbl_rank_loss,
}


@registry.register_trainer("global")
class PropertyTrainer(EnergyTrainer):
    """
    Trainer for fixed-split semi-supervised materials regression.

    Args:
        task (dict): Task configuration.
        model (dict): Model configuration.
        dataset (dict): Dataset configuration. The dataset needs to be a SinglePointLMDB dataset.
        optimizer (dict): Optimizer configuration.
        identifier (str): Experiment identifier that is appended to log directory.
        run_dir (str, optional): Path to the run directory where logs are to be saved.
            (default: :obj:`None`)
        is_debug (bool, optional): Run in debug mode.
            (default: :obj:`False`)
        is_hpo (bool, optional): Run hyperparameter optimization with Ray Tune.
            (default: :obj:`False`)
        print_every (int, optional): Frequency of printing logs.
            (default: :obj:`100`)
        seed (int, optional): Random number seed.
            (default: :obj:`None`)
        logger (str, optional): Type of logger to be used.
            (default: :obj:`tensorboard`)
        local_rank (int, optional): Local rank of the process, only applicable for distributed training.
            (default: :obj:`0`)
        amp (bool, optional): Run using automatic mixed precision.
            (default: :obj:`False`)
        slurm (dict): Slurm configuration. Currently just for keeping track.
            (default: :obj:`{}`)
    """

    def __init__(
        self,
        task,
        model,
        dataset,
        optimizer,
        identifier,
        normalizer=None,
        timestamp_id: Optional[str] = None,
        run_dir=None,
        is_debug: bool = False,
        is_hpo: bool = False,
        print_every: int = 100,
        seed=None,
        logger: str = "tensorboard",
        local_rank: int = 0,
        amp: bool = False,
        cpu: bool = False,
        slurm={},
        noddp: bool = False,
    ) -> None:
        self.dataset_info = {}

        super().__init__(
            task=task,
            model=model,
            dataset=dataset,
            optimizer=optimizer,
            identifier=identifier,
            normalizer=normalizer,
            timestamp_id=timestamp_id,
            run_dir=run_dir,
            is_debug=is_debug,
            is_hpo=is_hpo,
            print_every=print_every,
            seed=seed,
            logger=logger,
            local_rank=local_rank,
            amp=amp,
            cpu=cpu,
            slurm=slurm,
            noddp=noddp,
        )

    def load_seed(self, seed=None) -> None:
        # https://pytorch.org/docs/stable/notes/randomness.html
        if seed is None:
            return

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def load_datasets(self):
        self.parallel_collater = ParallelCollater(
            0 if self.cpu else 1,
            self.config["model_attributes"].get("otf_graph", False),
        )

        self.train_loader = self.val_loader = self.test_loader = None

        if self.config.get("dataset", None):
            self.load_seed_from_config()
            cv_index = self.config["task"].get("cross_validation", None)

            dataset_root = os.path.dirname(self.config["dataset"]["src"])
            split_root = os.path.join(dataset_root, str(cv_index))
            self.config["dataset"]["train"] = {
                "src": os.path.join(split_root, "train", "data.lmdb"),
                "normalize_labels": True,
            }
            self.config["dataset"]["val"] = {
                "src": os.path.join(split_root, "val", "data.lmdb"),
                "normalize_labels": True,
            }

            self.train_dataset = registry.get_dataset_class(
                self.config["task"]["dataset"]
            )(self.config["dataset"]["train"])

            per_epoch_steps = self.config["optim"].get("per_epoch_steps", 1000)
            num_samples = per_epoch_steps * self.config["optim"]["batch_size"]
            num_replicas = 1
            rank = 0

            self.train_loader = DataLoader(
                self.train_dataset,
                batch_size=self.config["optim"]["batch_size"],
                shuffle=False,
                pin_memory=not self.cpu,
                num_workers=self.config["optim"]["num_workers"],
                sampler=DistributedSampler(
                    self.train_dataset,
                    num_replicas=num_replicas,
                    rank=rank,
                    num_samples=num_samples,
                ),
                collate_fn=collate_fn,
            )

            self.val_dataset = registry.get_dataset_class(
                self.config["task"]["dataset"]
            )(self.config["dataset"]["val"])

            self.val_loader = DataLoader(
                self.val_dataset,
                batch_size=self.config["optim"]["batch_size"],
                shuffle=False,
                pin_memory=not self.cpu,
                num_workers=self.config["optim"]["num_workers"],
                collate_fn=collate_fn,
            )

            run_mode = self.config.get("task", {}).get("run_mode")
            if should_load_test(run_mode):
                self.config["dataset"]["test"] = {
                    "src": os.path.join(split_root, "test", "data.lmdb"),
                    "normalize_labels": True,
                }
                self.test_dataset = registry.get_dataset_class(
                    self.config["task"]["dataset"]
                )(self.config["dataset"]["test"])

                self.test_loader = DataLoader(
                    self.test_dataset,
                    batch_size=self.config["optim"]["batch_size"],
                    shuffle=False,
                    pin_memory=not self.cpu,
                    num_workers=self.config["optim"]["num_workers"],
                    collate_fn=collate_fn,
                )

            if self.config.get("task", {}).get("ulb", None):
                unlabeled_root = self.config["task"].get(
                    "unlabeled_root",
                    os.environ.get("MATRANK_UNLABELED_ROOT", "datasets/unlabeled"),
                )
                self.config["task"]["ulb"] = {
                    "src": os.path.join(
                        str(unlabeled_root),
                        self.config["task"]["ulb"],
                        "data.lmdb",
                    ),
                    "normalize_labels": True,
                }
                self.ulb_dataset = registry.get_dataset_class(
                    self.config["task"]["dataset"]
                )(self.config["task"]["ulb"])
                self.ulb_loader = DataLoader(
                    self.ulb_dataset,
                    batch_size=self.config["optim"]["batch_size"],
                    shuffle=False,
                    pin_memory=not self.cpu,
                    num_workers=0,
                    sampler=DistributedSampler(
                        self.ulb_dataset,
                        num_replicas=num_replicas,
                        rank=rank,
                        num_samples=num_samples,
                    ),
                    collate_fn=collate_fn,
                )
            else:
                self.ulb_loader = None

        # Normalizer for the dataset.
        # Compute mean, std of training set labels.
        self.normalizers = {}
        train_y = torch.tensor([float(_data.y_relaxed) for _data in self.train_dataset])
        if self.normalizer.get("normalize_labels", False):
            if "target_mean" in self.normalizer:
                self.normalizers["target"] = Normalizer(
                    mean=self.normalizer["target_mean"],
                    std=self.normalizer["target_std"],
                    device=self.device,
                )
            else:
                self.normalizers["target"] = Normalizer(
                    tensor=train_y,
                    device=self.device,
                )

        if "target" in self.normalizers:
            self.dataset_info["lb_targets"] = self.normalizers["target"].norm(
                train_y.to(self.device)
            )
        self.dataset_info["train_ulb_len"] = (
            len(self.ulb_dataset) if hasattr(self, "ulb_dataset") else 0
        )
        self.dataset_info["refine_iter"] = 1024

        self.load_seed_from_config()

    def load_model(self) -> None:
        # for model ensemble
        model_seed = self.config["model_attributes"].pop("model_seed", None)
        if model_seed is not None:
            self.load_seed(model_seed)
        super().load_model()
        if self.config["model"] == "rda":
            if self.dataset_info["train_ulb_len"] <= 0:
                raise ValueError("RDA requires a non-empty unlabeled dataset")
            self._unwrapped_model.initialize_rda(
                self.dataset_info["train_ulb_len"],
                self.dataset_info["lb_targets"],
            )

    def _compute_loss(self, out, batch_list, epoch=None):
        try:
            compute_loss = loss_fn_dict[self.config["model"]]
        except KeyError as exc:
            raise ValueError(
                f"Unsupported model in this package: {self.config['model']}"
            ) from exc
        return compute_loss(
            out,
            batch_list,
            self.normalizers["target"],
            self.loss_fn["energy"],
            epoch,
        )

    def train(self, disable_eval_tqdm: bool = False) -> None:
        ensure_fitted(self._unwrapped_model, warn=True)
        run_mode = self.config.get("task", {}).get("run_mode")
        assert_training_is_test_free(run_mode, self.test_loader)

        eval_every = self.config["optim"].get("eval_every", 100)

        primary_metric = self.config["task"].get(
            "primary_metric", self.evaluator.task_primary_metric[self.name]
        )
        self.best_val_metric = 1e9
        early_stop_patience = self.config["optim"].get("early_stop_patience", 10)
        no_improve_count = 0
        early_stop_triggered = False

        # Calculate start_epoch from step instead of loading the epoch number
        # to prevent inconsistencies due to different batch size in checkpoint.
        start_epoch = self.step // len(self.train_loader)

        for epoch_int in range(start_epoch, self.config["optim"]["max_epochs"]):

            self.train_loader.sampler.set_epoch(epoch_int)
            skip_steps = self.step % len(self.train_loader)
            train_loader_iter = iter(self.train_loader)
            if self.ulb_loader is not None:
                ulb_loader_iter = iter(self.ulb_loader)
            else:
                ulb_loader_iter = None
            for i in range(skip_steps, len(self.train_loader)):
                self.epoch = epoch_int + (i + 1) / len(self.train_loader)
                self.step = epoch_int * len(self.train_loader) + i + 1
                self.model.train()
                # Get a batch.
                batch = next(train_loader_iter)
                if ulb_loader_iter is not None:
                    ulb_batch = next(ulb_loader_iter)
                else:
                    ulb_batch = None
                # Forward, loss, backward.
                with torch.cuda.amp.autocast(enabled=self.scaler is not None):
                    out = self._forward(
                        batch, ulb_batch, epoch=self.epoch, step=self.step
                    )
                    loss = self._compute_loss(out, batch, epoch=self.epoch)

                loss = self.scaler.scale(loss) if self.scaler else loss
                self._backward(loss)
                scale = self.scaler.get_scale() if self.scaler else 1.0

                # Compute metrics.
                self.metrics = self._compute_metrics(
                    out,
                    batch,
                    self.evaluator,
                    metrics={},
                )
                self.metrics = self.evaluator.update(
                    "loss", loss.item() / scale, self.metrics
                )

                # Log metrics.
                log_dict = {k: self.metrics[k]["metric"] for k in self.metrics}
                log_dict.update(
                    {
                        "lr": self.scheduler.get_lr(),
                        "epoch": self.epoch,
                        "step": self.step,
                    }
                )
                if (
                    self.step % self.config["cmd"]["print_every"] == 0
                    and distutils.is_master()
                    and not self.is_hpo
                ):
                    log_str = ["{}: {:.2e}".format(k, v) for k, v in log_dict.items()]
                    logging.info(", ".join(log_str))
                    self.metrics = {}

                if self.logger is not None:
                    self.logger.log(
                        log_dict,
                        step=self.step,
                        split="train",
                    )

                # Evaluate on val set after every `eval_every` iterations.
                if self.step % eval_every == 0:
                    self.save(checkpoint_file="checkpoint.pt", training_state=True)

                    if self.val_loader is not None:
                        val_metrics = self.validate(
                            split="val",
                            disable_tqdm=disable_eval_tqdm,
                        )
                        if (
                            val_metrics[self.evaluator.task_primary_metric[self.name]][
                                "metric"
                            ]
                            < self.best_val_metric
                        ):
                            self.best_val_metric = val_metrics[
                                self.evaluator.task_primary_metric[self.name]
                            ]["metric"]
                            no_improve_count = 0  # Reset counter on improvement
                            self.save(
                                metrics=val_metrics,
                                checkpoint_file="best_checkpoint.pt",
                                training_state=False,
                            )
                        else:
                            # No improvement
                            no_improve_count += 1
                            logging.info(
                                f"No improvement for {no_improve_count}/{early_stop_patience} validations"
                            )
                            if no_improve_count >= early_stop_patience:
                                logging.info(
                                    f"Early stopping triggered after {no_improve_count} validations without improvement"
                                )
                                early_stop_triggered = True
                                break

                        if self.is_hpo:
                            self.hpo_update(
                                self.epoch,
                                self.step,
                                self.metrics,
                                val_metrics,
                            )

                if self.scheduler.scheduler_type == "ReduceLROnPlateau":
                    if self.step % eval_every == 0:
                        self.scheduler.step(
                            metrics=val_metrics[primary_metric]["metric"],
                        )
                else:
                    self.scheduler.step()

            torch.cuda.empty_cache()
            if early_stop_triggered:
                break

        self.train_dataset.close_db()
        if self.val_loader is not None:
            self.val_dataset.close_db()

    def _compute_metrics(self, out, batch_list, evaluator, metrics={}):
        energy_target = batch_list.y_relaxed
        if isinstance(out, tuple):
            out = {"energy": out[0]}
            if self.normalizer.get("normalize_labels", False):
                out["energy"] = self.normalizers["target"].denorm(out["energy"])
        else:
            out = {"energy": out}
            if self.normalizer.get("normalize_labels", False):
                out["energy"] = self.normalizers["target"].denorm(out["energy"])

        metrics = evaluator.eval(
            out,
            {"energy": energy_target},
            prev_metrics=metrics,
        )

        # success error
        def success_error(prediction, target):
            error = torch.abs(target - prediction)
            success_mask = error <= 0.100000000
            error[success_mask] = 1.0
            error[~success_mask] = 0.0
            return {
                "metric": torch.mean(error).item(),
                "total": torch.sum(error).item(),
                "numel": prediction.numel(),
            }

        res = success_error(out["energy"], energy_target)
        metrics = evaluator.update("success_rate", res, metrics)
        return metrics

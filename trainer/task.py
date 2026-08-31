import os
import logging
import numpy as np
import torch
from torch.utils.data import DataLoader
from ocpmodels.common.registry import registry
from ocpmodels.tasks.task import BaseTask
from trainer.property_trainer import collate_fn
from utils.site_accuracy import calc_accuracy


@registry.register_task("pretrain")
class PretrainTask(BaseTask):
    def _process_error(self, e: RuntimeError) -> None:
        e_str = str(e)
        if (
            "find_unused_parameters" in e_str
            and "torch.nn.parallel.DistributedDataParallel" in e_str
        ):
            for name, parameter in self.trainer.model.named_parameters():
                if parameter.requires_grad and parameter.grad is None:
                    logging.warning(
                        f"Parameter {name} has no gradient. Consider removing it from the model."
                    )

    def run(self) -> None:
        try:
            self.trainer.train(
                disable_eval_tqdm=self.config.get("hide_eval_progressbar", False)
            )
        except RuntimeError as e:
            self._process_error(e)
            raise e


@registry.register_task("attn4sites")
class SiteTask(BaseTask):
    def run(self) -> None:
        assert (
            self.trainer.test_loader is not None
        ), "Test dataset is required for making predictions"
        assert self.config["checkpoint"]

        train_res = self.trainer.pred_sites(
            self.trainer.train_loader,
            results_file="train_preds",
            disable_tqdm=self.config.get("hide_eval_progressbar", False),
        )

        valid_res = self.trainer.pred_sites(
            self.trainer.val_loader,
            results_file="valid_preds",
            disable_tqdm=self.config.get("hide_eval_progressbar", False),
        )

        test_res = self.trainer.pred_sites(
            self.trainer.test_loader,
            results_file="test_preds",
            disable_tqdm=self.config.get("hide_eval_progressbar", False),
        )

        train_acc = calc_accuracy(train_res)
        valid_acc = calc_accuracy(valid_res)
        test_acc = calc_accuracy(test_res)
        all_acc = calc_accuracy(train_res + valid_res + test_res)
        logging.info(f"Site accuracy on train set {train_acc}")
        logging.info(f"Site accuracy on valid set {valid_acc}")
        logging.info(f"Site accuracy on test set {test_acc}")
        logging.info(f"Site accuracy on whole dataset {all_acc}")


class _PredictSplitTask(BaseTask):
    split_name = ""
    loader_attr = ""

    def run(self) -> None:
        loader = getattr(self.trainer, self.loader_attr, None)
        assert (
            loader is not None
        ), f"{self.split_name.title()} dataset is required for making {self.split_name} predictions"
        assert self.config["checkpoint"]

        self.trainer.model.eval()
        pred_ids = []
        pred_source_ids = []
        pred_energy = []
        target_ids = []
        target_source_ids = []
        target_energy = []
        record_offset = 0

        with torch.no_grad():
            for batch in loader:
                batch_obj = batch[0] if isinstance(batch, (list, tuple)) else batch
                with torch.cuda.amp.autocast(enabled=self.trainer.scaler is not None):
                    out = self.trainer._forward(batch)

                if isinstance(out, tuple):
                    energy = out[0]
                elif isinstance(out, dict):
                    energy = out["energy"]
                else:
                    energy = out

                if (
                    self.trainer.normalizers is not None
                    and "target" in self.trainer.normalizers
                ):
                    denorm_input = energy
                    if denorm_input.dim() == 1:
                        denorm_input = denorm_input.unsqueeze(-1)
                    energy = (
                        self.trainer.normalizers["target"].denorm(denorm_input).view(-1)
                    )

                target = batch_obj.y_relaxed.view(-1)
                sample_count = len(target)
                sid = getattr(batch_obj, "sid", None)
                if sid is None:
                    source_ids = None
                else:
                    if hasattr(sid, "view"):
                        source_ids = [
                            str(x) for x in sid.view(-1).detach().cpu().tolist()
                        ]
                    elif isinstance(sid, (list, tuple)):
                        source_ids = [str(x) for x in sid]
                    else:
                        source_ids = [str(sid)]

                ids = [
                    f"{self.split_name}:{index:08d}"
                    for index in range(record_offset, record_offset + sample_count)
                ]
                if source_ids is None or len(source_ids) != sample_count:
                    source_ids = ids
                record_offset += sample_count

                pred_ids.extend(ids)
                pred_source_ids.extend(source_ids)
                target_ids.extend(ids)
                target_source_ids.extend(source_ids)
                pred_energy.extend(energy.detach().cpu().view(-1).tolist())
                target_energy.extend(target.detach().cpu().view(-1).tolist())

        pred_fpath = os.path.join(
            self.trainer.config["cmd"]["results_dir"],
            f"{self.trainer.name}_{self.split_name}_predictions.npz",
        )
        logging.info(f"Writing {self.split_name} predictions to {pred_fpath}")
        np.savez_compressed(
            pred_fpath,
            ids=np.array(pred_ids),
            source_ids=np.array(pred_source_ids),
            energy=np.array(pred_energy, dtype=float),
        )

        results_fpath = os.path.join(
            self.trainer.config["cmd"]["results_dir"],
            f"{self.trainer.name}_{self.split_name}_targets.npz",
        )
        logging.info(f"Writing {self.split_name} targets to {results_fpath}")
        np.savez_compressed(
            results_fpath,
            ids=np.array(target_ids),
            source_ids=np.array(target_source_ids),
            energy=np.array(target_energy, dtype=float),
        )


@registry.register_task("predict_val")
class PredictValTask(_PredictSplitTask):
    split_name = "val"
    loader_attr = "val_loader"


@registry.register_task("predict_test")
class PredictTestTask(_PredictSplitTask):
    split_name = "test"
    loader_attr = "test_loader"


@registry.register_task("embed")
class EmbeddingTask(BaseTask):
    def _make_loader(self, dataset):
        return DataLoader(
            dataset,
            batch_size=self.trainer.config["optim"].get(
                "eval_batch_size", self.trainer.config["optim"]["batch_size"]
            ),
            shuffle=False,
            pin_memory=True,
            num_workers=self.trainer.config["optim"].get("num_workers", 0),
            collate_fn=collate_fn,
        )

    @staticmethod
    def _value_list(value, expected_len):
        if value is None:
            return None
        if hasattr(value, "detach"):
            values = value.detach().cpu().view(-1).tolist()
        elif isinstance(value, (list, tuple)):
            values = []
            for item in value:
                if hasattr(item, "detach"):
                    item = item.detach().cpu().view(-1).tolist()
                    values.extend(item)
                else:
                    values.append(item)
        else:
            values = [value]

        values = [str(v) for v in values]
        if len(values) != expected_len:
            return None
        return values

    def _batch_ids(self, batch_obj, split, offset, expected_len):
        for attr in ("sid", "id"):
            values = self._value_list(getattr(batch_obj, attr, None), expected_len)
            if values is not None:
                return values
        return [f"{split}_{offset + i}" for i in range(expected_len)]

    @staticmethod
    def _batch_targets(batch_obj, expected_len):
        target = getattr(batch_obj, "y_relaxed", None)
        if target is None:
            target = getattr(batch_obj, "y", None)
        if target is None:
            return [np.nan] * expected_len
        target = target.detach().cpu().view(-1).tolist()
        if len(target) != expected_len:
            return [np.nan] * expected_len
        return target

    def _feature_model(self):
        model = self.trainer._unwrapped_model
        if hasattr(model, "ema_model"):
            return model.ema_model
        if hasattr(model, "model"):
            return model.model
        return model

    def _forward_features(self, feature_model, batch_obj):
        try:
            out = feature_model(batch_obj, use_arc=True)
        except TypeError:
            out = feature_model(batch_obj, only_feat=True)
        if isinstance(out, dict):
            return out["feat"]
        return out

    def run(self) -> None:
        assert self.config["checkpoint"], "Checkpoint is required for embedding export"

        split_datasets = [
            ("train", getattr(self.trainer, "train_dataset", None)),
            ("val", getattr(self.trainer, "val_dataset", None)),
            ("test", getattr(self.trainer, "test_dataset", None)),
            ("unlabeled", getattr(self.trainer, "ulb_dataset", None)),
        ]
        split_datasets = [
            (name, dataset) for name, dataset in split_datasets if dataset is not None
        ]
        assert split_datasets, "No datasets were loaded for embedding export"

        src = self.trainer.config["dataset"]["src"]
        dataset_name = os.path.basename(os.path.dirname(src))
        feature_model = self._feature_model()
        feature_model.eval()

        embeddings = []
        splits = []
        dataset_names = []
        ids = []
        targets = []

        with torch.no_grad():
            for split, dataset in split_datasets:
                loader = self._make_loader(dataset)
                offset = 0
                for batch in loader:
                    batch_obj = batch[0] if isinstance(batch, (list, tuple)) else batch
                    batch_obj = batch_obj.to(self.trainer.device)
                    with torch.cuda.amp.autocast(
                        enabled=self.trainer.scaler is not None
                    ):
                        feat = self._forward_features(feature_model, batch_obj)

                    feat = feat.detach().cpu()
                    batch_len = feat.shape[0]
                    embeddings.append(feat.numpy())
                    splits.extend([split] * batch_len)
                    dataset_names.extend([dataset_name] * batch_len)
                    ids.extend(self._batch_ids(batch_obj, split, offset, batch_len))
                    targets.extend(self._batch_targets(batch_obj, batch_len))
                    offset += batch_len

                logging.info(f"Exported {offset} {split} embeddings for {dataset_name}")

        output_path = os.path.join(
            self.trainer.config["cmd"]["results_dir"],
            f"{self.trainer.name}_embeddings.npz",
        )
        logging.info(f"Writing embeddings to {output_path}")
        np.savez_compressed(
            output_path,
            embedding=np.concatenate(embeddings, axis=0),
            split=np.array(splits),
            dataset=np.array(dataset_names),
            ids=np.array(ids),
            target=np.array(targets, dtype=float),
        )


@registry.register_task("uncertainty")
class UncertainTask(BaseTask):
    def setup(self, trainer) -> None:
        self.trainer = trainer

        # get paths of all trainer pt files
        assert os.path.isdir(self.config["checkpoint"])
        self.pt_paths = []
        for file in os.listdir(self.config["checkpoint"]):
            if os.path.splitext(file)[-1] == ".pt":
                pt_path = os.path.join(self.config["checkpoint"], file)
                self.pt_paths.append(pt_path)
        # self.trainer.load_checkpoint(self.config["checkpoint"])

        # save checkpoint path to runner state for slurm resubmissions
        self.chkpt_path = os.path.join(
            self.trainer.config["cmd"]["checkpoint_dir"], "checkpoint.pt"
        )

    def run(self) -> None:
        # load whole dataset and dataloader
        self._dataset = registry.get_dataset_class(
            self.trainer.config["task"]["dataset"]
        )(self.trainer.config["dataset"])
        self._sampler = self.trainer.get_sampler(
            self._dataset,
            self.trainer.config["optim"]["batch_size"],
            shuffle=False,
        )
        self._loader = self.trainer.get_dataloader(
            self._dataset,
            self._sampler,
        )

        # make predictions on each checkpoint
        predictions = []
        for i, pt_path in enumerate(self.pt_paths):
            # logging.info(f"Loading checkponit{i} run begins")
            self.trainer.load_checkpoint(pt_path)
            prediction = self.trainer.predict(
                self._loader,
                disable_tqdm=self.config.get("hide_eval_progressbar", False),
            )
            predictions.append(prediction["energy"])
        predictions = torch.tensor(predictions)

        # get mean and std for all predictions
        pred_mean = predictions.mean(dim=0)
        pred_std = predictions.std(dim=0)

        # get true values
        true_y = [_data.y_relaxed for _data in self._dataset]
        true_y = torch.tensor(true_y)

        # save results
        results = {
            "pred_mean": pred_mean,
            "pred_std": pred_std,
            "true_y": true_y,
        }
        results_fpath = os.path.join(
            self.trainer.config["cmd"]["results_dir"],
            "results.pt",
        )
        logging.info(f"Writing results to {results_fpath}")
        torch.save(results, results_fpath)

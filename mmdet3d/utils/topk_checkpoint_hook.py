# SPDX-License-Identifier: MIT

"""Retain the best K epoch checkpoints according to a validation metric."""

import json
import math
import os
import shutil
from typing import Dict, List

from mmcv.runner import Hook, get_dist_info

from mmdet3d.utils.checkpoint_ranking import rank_topk_records


EVAL_CHECKPOINT_ENV = "V2XFUSION_EVAL_CHECKPOINT"


class EvaluationCheckpointNameHook(Hook):
    """Expose the current epoch checkpoint name to the dataset evaluator."""

    def __init__(
        self,
        interval: int = 5,
        filename_tmpl: str = "epoch_{}.pth",
    ) -> None:
        if int(interval) < 1:
            raise ValueError("interval must be positive")
        self.interval = int(interval)
        self.filename_tmpl = str(filename_tmpl)

    def after_train_epoch(self, runner) -> None:
        if not self.every_n_epochs(runner, self.interval):
            return
        epoch = runner.epoch + 1
        os.environ[EVAL_CHECKPOINT_ENV] = self.filename_tmpl.format(epoch)


class TopKMetricCheckpointHook(Hook):
    """Run after evaluation and remove checkpoints outside the best K."""

    def __init__(
        self,
        metric: str = "dair/3d_mAP_moderate",
        top_k: int = 3,
        interval: int = 5,
        rule: str = "greater",
        filename_tmpl: str = "epoch_{}.pth",
        state_file: str = "topk_checkpoints.json",
    ) -> None:
        if rule not in ("greater", "less"):
            raise ValueError("rule must be 'greater' or 'less'")
        if int(top_k) < 1 or int(interval) < 1:
            raise ValueError("top_k and interval must be positive")
        self.metric = str(metric)
        self.top_k = int(top_k)
        self.interval = int(interval)
        self.rule = rule
        self.filename_tmpl = str(filename_tmpl)
        self.state_file = str(state_file)

    def _state_path(self, runner) -> str:
        return os.path.join(runner.work_dir, self.state_file)

    def _load_records(self, runner) -> List[Dict]:
        state_path = self._state_path(runner)
        if not os.path.isfile(state_path):
            return []
        try:
            with open(state_path, "r", encoding="utf-8") as handle:
                state = json.load(handle)
        except (OSError, ValueError) as error:
            runner.logger.warning(
                "Unable to read %s: %s; rebuilding Top-K state.",
                state_path,
                error,
            )
            return []
        if state.get("metric") != self.metric or state.get("rule") != self.rule:
            runner.logger.warning(
                "Ignoring incompatible Top-K state in %s.", state_path
            )
            return []
        records = []
        for record in state.get("checkpoints", []):
            checkpoint = os.path.join(runner.work_dir, record["checkpoint"])
            if os.path.isfile(checkpoint):
                records.append(record)
        return records

    def _save_records(self, runner, records: List[Dict]) -> None:
        state = {
            "metric": self.metric,
            "rule": self.rule,
            "top_k": self.top_k,
            "checkpoints": records,
        }
        state_path = self._state_path(runner)
        temporary_path = state_path + ".tmp"
        with open(temporary_path, "w", encoding="utf-8") as handle:
            json.dump(state, handle, ensure_ascii=False, indent=2)
        os.replace(temporary_path, state_path)

    @staticmethod
    def _safe_remove_checkpoint(runner, checkpoint_name: str) -> None:
        work_dir = os.path.abspath(runner.work_dir)
        checkpoint_path = os.path.abspath(
            os.path.join(work_dir, checkpoint_name)
        )
        if os.path.dirname(checkpoint_path) != work_dir:
            raise ValueError("checkpoint path escaped runner.work_dir")
        if os.path.isfile(checkpoint_path):
            os.remove(checkpoint_path)
            runner.logger.info("Removed non-Top-K checkpoint: %s", checkpoint_path)

    @staticmethod
    def _replace_link_or_copy(source: str, destination: str) -> None:
        if os.path.lexists(destination):
            os.remove(destination)
        try:
            os.symlink(os.path.basename(source), destination)
        except OSError:
            shutil.copy2(source, destination)

    def _refresh_latest(self, runner, records: List[Dict]) -> None:
        if not records:
            return
        best_path = os.path.join(runner.work_dir, records[0]["checkpoint"])
        latest_path = os.path.join(runner.work_dir, "latest.pth")
        self._replace_link_or_copy(best_path, latest_path)

    def after_train_epoch(self, runner) -> None:
        if not self.every_n_epochs(runner, self.interval):
            return
        rank, _ = get_dist_info()
        if rank != 0:
            return

        score = runner.log_buffer.output.get(self.metric)
        epoch = runner.epoch + 1
        checkpoint_name = self.filename_tmpl.format(epoch)
        checkpoint_path = os.path.join(runner.work_dir, checkpoint_name)
        if score is None:
            runner.logger.warning(
                "Metric '%s' is absent after epoch %d; checkpoint ranking "
                "was skipped. Available keys: %s",
                self.metric,
                epoch,
                sorted(runner.log_buffer.output.keys()),
            )
            return
        score = float(score)
        if not math.isfinite(score):
            runner.logger.warning(
                "Metric '%s' is non-finite at epoch %d; ranking was skipped.",
                self.metric,
                epoch,
            )
            return
        if not os.path.isfile(checkpoint_path):
            runner.logger.warning(
                "Expected checkpoint %s does not exist; ensure checkpoint "
                "and evaluation intervals are both %d.",
                checkpoint_path,
                self.interval,
            )
            return

        records = self._load_records(runner)
        new_record = {
            "epoch": int(epoch),
            "score": score,
            "checkpoint": checkpoint_name,
        }
        retained, dropped = rank_topk_records(
            records, new_record, self.top_k, self.rule
        )
        for record in dropped:
            self._safe_remove_checkpoint(runner, record["checkpoint"])
        self._save_records(runner, retained)
        self._refresh_latest(runner, retained)
        summary = ", ".join(
            "epoch {}={:.4f}".format(record["epoch"], record["score"])
            for record in retained
        )
        runner.logger.info(
            "Top-%d checkpoints by %s: %s",
            self.top_k,
            self.metric,
            summary,
        )

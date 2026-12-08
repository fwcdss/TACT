import os
import json
import time
import math
import torch
import torch.nn as nn
import transformers
import numpy as np

from abc import ABC
from math import sqrt
from argparse import Namespace
from torch.utils.data import DataLoader
from typing import Any, Dict, Optional, Union
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from src.utils.tools import mean_absolute_percentage_error

from ..utils import PREFIX_CHECKPOINT_DIR
from ..utils.tools import init_logger, init_tb_writer, speed_metrics, softmax
from ..utils.trainer_callback import TrainerState, TrainerControl, CallbackHandler, DefaultFlowCallback, ProgressCallback, EarlyStoppingCallback


DEFAULT_CALLBACKS = [DefaultFlowCallback]
DEFAULT_PROGRESS_CALLBACK = ProgressCallback
DEFAULT_EARLYSTOP_CALLBACK = EarlyStoppingCallback


class BasicTrainer(ABC):
    """
    Abstract Trainer
    """

    def __init__(
            self,
            args: Namespace,
            model: Optional[nn.Module],
            train_dataloader: Optional[DataLoader],
            eval_dataloader: Optional[DataLoader] = None,
            optimizer: Optional[torch.optim.Optimizer] = None,
            scheduler: Optional[transformers.get_linear_schedule_with_warmup] = None,
    ):
        self.args = args
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler

        self.state = TrainerState()
        self.control = TrainerControl()

        self.callback_handler = CallbackHandler(
            DEFAULT_CALLBACKS, self.model, self.optimizer, self.scheduler
        )
        self.callback_handler.add_callback(None if self.args.switch.disable_tqdm else DEFAULT_PROGRESS_CALLBACK)
        self.callback_handler.add_callback(None if self.args.switch.disable_early_stopping else DEFAULT_EARLYSTOP_CALLBACK(early_stopping_patience=self.args.early_stop_patience))

        if args.switch.do_train:
            self.train_dataloader = train_dataloader
            self.eval_dataloader = eval_dataloader

            self.logger = init_logger(self.args.path.logging_dir, f'{self.args.seed}')
            self.tb_writer = init_tb_writer(self.args.path.logging_dir)

    def _create_optimizer_and_scheduler(self, num_training_steps: int):
        # optimizer
        if self.optimizer is None:
            self.optimizer = torch.optim.Adam(lr=self.args.learning_rate, params=self.model.parameters())

        # scheduler
        if self.scheduler is None:
            if self.args.warmup_steps == 0 and self.args.warmup_ratio == 0:
                print('Both warmup_steps and warmup_ratio are equal to 0, schedular deactivated')
            else:
                assert self.args.warmup_steps < num_training_steps, "warmup_steps must be less than num_training_steps"

                if self.args.warmup_steps > 0:
                    warmup_steps = self.args.warmup_steps
                else:
                    warmup_steps = self.args.warmup_ratio * num_training_steps

                self.scheduler = get_linear_schedule_with_warmup(
                    self.optimizer,
                    num_warmup_steps=warmup_steps,
                    num_training_steps=num_training_steps,
                )

    def compute_metrics(self, y_predict: np.array, y_true: np.array) -> Dict[str, float]:
        mse = mean_squared_error(y_true, y_predict)
        rmse = sqrt(mse)
        mae = mean_absolute_error(y_true, y_predict)
        mape = mean_absolute_percentage_error(y_true, y_predict)
        r2 = r2_score(y_true, y_predict)

        return {
            "mse": round(float(mse), 3),
            "rmse": round(float(rmse), 3),
            "mae": round(float(mae), 3),
            "mape": round(float(mape), 3),
            "r2": round(float(r2), 3),
        }

    def train(self):
        self.model = self._move_model_to_device(self.model, self.args.device)

        return self._inner_training_loop()

    def _inner_training_loop(self):
        # Setting up training control variables:
        # number of training epochs: num_train_epochs
        # number fo training steps per epoch: num_update_steps_per_epoch
        # total number of training steps execute: max_steps
        total_train_batch_size = self.args.batch_size * self.args.gradient_accumulation_steps

        len_dataloader = len(self.train_dataloader)
        num_update_steps_per_epoch = len_dataloader // self.args.gradient_accumulation_steps
        num_update_steps_per_epoch = max(num_update_steps_per_epoch, 1)
        num_examples = self.num_examples(self.train_dataloader)
        if self.args.max_steps > 0:
            max_steps = self.args.max_steps
            num_train_epochs = self.args.max_steps // num_update_steps_per_epoch + int(
                self.args.max_steps % num_update_steps_per_epoch
            )
            num_train_samples = self.args.max_steps * total_train_batch_size
        else:
            max_steps = math.ceil(self.args.num_train_epochs * num_update_steps_per_epoch)
            num_train_epochs = math.ceil(self.args.num_train_epochs)
            num_train_samples = self.num_examples(self.train_dataloader)

        if self.args.switch.load_best_model_at_end:
            if self.args.save_strategy == 'steps':
                assert self.args.save_steps <= max_steps, \
                    '--load_best_model_at_end requires max_steps greater than save_steps.'
            elif self.args.save_strategy == 'epoch':
                assert num_train_epochs >= 1, \
                    '--load_best_model_at_end requires num_train_epochs greater than 1.'

        # create optimizer and scheduler
        schedular_max_steps = self.args.task_params.schedular_max_steps
        if isinstance(schedular_max_steps, (float, int)):
            print(f'schedular_max_steps exists, {schedular_max_steps} will be applied to max_steps of schedular')
            schedular_max_steps = schedular_max_steps
        else:
            schedular_max_steps = max_steps
        self._create_optimizer_and_scheduler(num_training_steps=schedular_max_steps)

        self.logger.info('******* Running training *******')
        self.logger.info(f'Num examples = {num_examples}')
        self.logger.info(f'Num epochs = {num_train_epochs}')
        self.logger.info(f'Total train batch size = {total_train_batch_size}')
        self.logger.info(f'Total optimizition steps = {max_steps}')
        self.logger.info(f'Gradient Accumulation steps = {self.args.gradient_accumulation_steps}')

        start_time = time.time()

        self.state.epoch = 0
        self.state.max_steps = max_steps
        self.state.num_train_epochs = self.args.num_train_epochs

        self.model.zero_grad()

        self.control = self.callback_handler.on_train_begin(self.args, self.state, self.control)

        steps_in_epoch = len(self.train_dataloader)
        tr_loss = torch.tensor(0.0).to(self.args.device)

        self._total_loss_scalar = 0.0
        self._globalstep_last_logged = self.state.global_step

        for epoch in range(self.args.num_train_epochs):
            self.control = self.callback_handler.on_epoch_begin(self.args, self.state, self.control)

            step = -1
            for step, batch in enumerate(self.train_dataloader):
                if step % self.args.gradient_accumulation_steps == 0:
                    self.control = self.callback_handler.on_step_begin(self.args, self.state, self.control)

                # loss will be back-propagated for each single steps(actual batch), while model(gradient)
                # will be updated for each nominal steps(batch * gradient_accumulation_steps)
                tr_loss_step = self.training_step(batch)

                if torch.isnan(tr_loss_step) or torch.isinf(tr_loss_step):
                    # if loss is nan or inf simply add the average of previous logged losses
                    tr_loss += tr_loss / (1 + self.state.global_step - self._globalstep_last_logged)
                else:
                    tr_loss += tr_loss_step

                if (step + 1) % self.args.gradient_accumulation_steps == 0 or (
                        self.args.gradient_accumulation_steps > steps_in_epoch == (step + 1)
                ):
                    self.optimizer.step()
                    if self.scheduler:
                        self.scheduler.step()

                    self.model.zero_grad()

                    self.state.global_step += 1
                    self.state.epoch = epoch + (step + 1) / steps_in_epoch

                    self.control = self.callback_handler.on_step_end(self.args, self.state, self.control,
                                                                     train_loss=tr_loss.item() / (step + 1))
                    self._maybe_log_save_evaluate(tr_loss)
                else:
                    self.callback_handler.on_substep_end(self.args, self.state, self.control)

                if self.control.should_epoch_stop or self.control.should_training_stop:
                    break
            if step < 0:
                print('not a single sample in your dataloader, stopping training at step')
                self.control.should_training_stop = True

            self.control = self.callback_handler.on_epoch_end(self.args, self.state, self.control)
            self._maybe_log_save_evaluate(tr_loss)

            if self.control.should_training_stop:
                break

        if self.args.switch.do_eval and self.args.switch.load_best_model_at_end:
            self._load_best_model()

        if self.args.switch.keep_only_one_model:
            self._delete_models()

        # add remaining tr_loss
        self._total_loss_scalar += tr_loss.item()
        train_loss = self._total_loss_scalar / self.state.global_step

        metrics = speed_metrics('train', start_time, num_samples=num_train_samples, num_steps=self.state.max_steps)
        metrics['train_loss'] = train_loss

        self.log(metrics)

        self.control = self.callback_handler.on_train_end(self.args, self.state, self.control)

        return self.model

    def training_step(self, inputs: Dict[str, Union[torch.Tensor, Any]]) -> torch.Tensor:
        """
        Perform a training step on a batch of inputs.

        :param inputs:
        :return: training loss on this batch
        """
        self.model.train()

        inputs = self._prepare_inputs(inputs)

        outputs = self.model(**inputs)

        loss = outputs['loss']

        if self.args.gradient_accumulation_steps > 1:   # loss needs to be scaled by gradient accumulation steps
            loss = loss / self.args.gradient_accumulation_steps

        loss.backward()

        return loss.detach()

    def _maybe_log_save_evaluate(self, tr_loss):
        if self.control.should_log:
            logs = {}

            tr_loss_scalar = tr_loss.clone().item()

            # reset tr_loss to zero
            tr_loss -= tr_loss

            if self.state.global_step == self._globalstep_last_logged == 1:
                raise ZeroDivisionError('Caused by the fact that logging_first_step == True and the dataloader '
                                        'contains only one batch, set logging_first_step == False instead ')
            logs['train_loss'] = round(tr_loss_scalar / (self.state.global_step - self._globalstep_last_logged), 4)

            self._total_loss_scalar += tr_loss_scalar
            self._globalstep_last_logged = self.state.global_step

            self.log(logs)

        metrics = None
        if self.args.switch.do_eval and self.control.should_evaluate:
            if isinstance(self.eval_dataloader, dict):
                # place holder for multi-evaluation, code can not be used directly.
                for eval_dataset_name, eval_dataloader in self.eval_dataloader.items():
                    eval_res = self.evaluate(
                        model=self.model,
                        eval_dataloader=eval_dataloader,
                        metric_key_prefix=f'eval_{eval_dataset_name}',
                    )
                    metrics = eval_res['metrics']
            else:
                eval_res = self.evaluate(
                    model=self.model,
                    eval_dataloader=self.eval_dataloader
                )
                metrics = eval_res['metrics']

        if self.control.should_save:
            self._save_checkpoint(model=self.model, metrics=metrics)
            self.control = self.callback_handler.on_save(self.args, self.state, self.control)

    def _prepare_inputs(self, inputs: Dict[str, Union[torch.Tensor, Any]]) -> Dict[str, Union[torch.Tensor, Any]]:
        """
        Reference:
        - transformers.trainer.Trainer._prepare_inputs

        Prepare :obj:`inputs` before feeding them to the model, converting them to tensors if they are not already and
        handling potential state.
        """
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                inputs[k] = v.to(self.args.device)

        return inputs

    def evaluate(
            self,
            model: nn.Module,
            eval_dataloader: DataLoader,
            metric_key_prefix: str = 'eval',
    ) -> Dict[str, Any]:
        model.eval()

        # containers
        logits_host = None
        labels_host = None
        lengths_host = None

        steps = 0
        tr_loss = 0.0
        for batch in eval_dataloader:
            outputs = self.prediction_step(model, batch)

            loss = outputs['loss']
            tr_loss += loss

            logits = outputs['logits']
            if logits is not None:
                logits_host = logits if logits_host is None else np.concatenate([logits_host, logits], axis=0)

            labels = outputs['labels']
            if labels is not None:
                labels_host = labels if labels_host is None else np.concatenate([labels_host, labels], axis=0)

            lengths = outputs.get('length')
            if lengths is not None:
                lengths_host = lengths if lengths_host is None else np.concatenate([lengths_host, lengths], axis=0)

            steps += 1

        metrics = self.compute_metrics(logits_host, labels_host)
        metrics['loss'] = round(tr_loss / steps, 4)

        for key in list(metrics.keys()):
            if not key.startswith(f'{metric_key_prefix}_'):
                metrics[f'{metric_key_prefix}_{key}'] = metrics.pop(key)
                if self.args.switch.do_train:
                    self.log(metrics)

        self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, metrics)

        return {
            'logits': logits_host,
            'labels': labels_host,
            'length': lengths_host,
            'metrics': metrics,
        }

    def predict(
            self,
            model: nn.Module,
            test_dataloader: DataLoader,
    ) -> Dict[str, Any]:
        model.eval()

        # containers
        logits_host = None
        labels_host = None
        lengths_host = None
        for batch in test_dataloader:
            outputs = self.prediction_step(model, batch)

            logits = outputs['logits']
            if logits is not None:
                logits_host = logits if logits_host is None else np.concatenate([logits_host, logits], axis=0)

            labels = outputs['labels']
            if labels is not None:
                labels_host = labels if labels_host is None else np.concatenate([labels_host, labels], axis=0)

            lengths = outputs.get('length')
            if lengths is not None:
                lengths_host = lengths if lengths_host is None else np.concatenate([lengths_host, lengths], axis=0)

            self.control = self.callback_handler.on_prediction_step(self.args, self.state, self.control, dataloader=test_dataloader)

        metrics = None
        if labels_host is not None:
            metrics = self.compute_metrics(logits_host, labels_host)
            if self.args.switch.do_train:
                self.log(metrics, prediction=True)

        return {
            'logits': logits_host,
            'labels': labels_host,
            'length': lengths_host,
            'metrics': metrics,
        }

    def prediction_step(self, model: nn.Module, inputs: Dict[str, Union[torch.Tensor, Any]]) -> Dict[str, Any]:
        inputs = self._prepare_inputs(inputs)

        with torch.no_grad():
            outputs = model(**inputs)

            logits = outputs['logits'].detach().cpu().numpy()
            lengths = outputs.get('length')

            labels = None
            loss = None
            if 'labels' in inputs:
                labels = outputs['labels'].detach().cpu().numpy()
                loss = outputs['loss'].detach().item()

        return {
            'logits': logits,
            'length': lengths,
            'loss': loss,
            'labels': labels,
        }

    def _save_checkpoint(self, model: nn.Module, metrics=None):
        # Save model checkpoint
        sign = self.args.seed
        # state_dict of model checkpoint
        checkpoint_filename = f'{PREFIX_CHECKPOINT_DIR}-seed{sign}-{self.state.global_step}'
        cp_output_path = os.path.join(self.args.path.output_dir, checkpoint_filename)
        state_dict_dict = {'checkpoint': model.state_dict()}
        # state_dict and optimizer and schedular
        if self.args.switch.save_optimizer_and_schedular:
            state_dict_dict['optimizer'] = self.optimizer.state_dict()
            if self.scheduler is not None:
                state_dict_dict['schedular'] = self.scheduler.state_dict()
        # Save
        torch.save(state_dict_dict, cp_output_path)

        # Determine the new best metric / best model checkpoint
        if metrics is not None and self.args.metric_for_best_model is not None:
            metric_to_check = self.args.metric_for_best_model
            if not metric_to_check.startswith('eval_'):
                metric_to_check = f'eval_{metric_to_check}'
            metric_value = metrics[metric_to_check]

            operator = np.greater if self.args.greater_is_better else np.less
            if self.state.best_metric is None \
                    or self.state.best_model_checkpoint is None \
                    or operator(metric_value, self.state.best_metric):
                self.state.best_metric = metric_value
                self.state.best_model_checkpoint = cp_output_path

    def _load_best_model(self):
        best_model_path = self.state.best_model_checkpoint
        self.logger.info(f'Loading best model from {best_model_path} (score: {self.state.best_metric})')

        if os.path.exists(best_model_path):
            # we load the model state dict on the CPU to avoid an OOM error.
            state_dict = torch.load(best_model_path, map_location='cpu')
            if isinstance(state_dict, dict) and 'checkpoint' in state_dict:
                self.model.load_state_dict(state_dict['checkpoint'])
            else:
                self.model.load_state_dict(state_dict)
        else:
            self.logger.info(f'best model from {best_model_path} do not exist')

    def load_model(self, model_path: str):
        print(f'loading pretrained model from {model_path}')
        state_dict = torch.load(model_path, map_location='cpu')
        if isinstance(state_dict, dict) and 'checkpoint' in state_dict:
            self.model.load_state_dict(state_dict['checkpoint'])
        else:
            self.model.load_state_dict(state_dict)

        self.model = self._move_model_to_device(self.model, self.args.device)

        return self.model

    def _delete_models(self):
        sign = f'seed{self.args.seed}'

        checkpoint_host = [file_name for file_name in os.listdir(self.args.path.output_dir)
                           if file_name.startswith(PREFIX_CHECKPOINT_DIR) and sign in file_name]

        if self.state.best_model_checkpoint is not None:
            # keep best checkpoint
            checkpoint_to_keep = self.state.best_model_checkpoint
        else:
            # keep latest checkpoint
            checkpoint = sorted(checkpoint_host, key=lambda k: int(k.split('-')[-1]), reverse=True)[0]
            checkpoint_to_keep = os.path.join(self.args.path.output_dir, checkpoint)

        for checkpoint in checkpoint_host:
            checkpoint_cur = os.path.join(self.args.path.output_dir, checkpoint)
            if checkpoint_cur != checkpoint_to_keep:
                os.remove(checkpoint_cur)

    def num_examples(self, dataloader: DataLoader) -> int:
        """
        Help to get number of samples in a DataLoader

        :param dataloader:
        :return: int, number of samples
        """
        try:
            return len(dataloader.dataset)
        except (NameError, AttributeError, TypeError):
            return len(dataloader) * self.args.batch_size

    @staticmethod
    def _move_model_to_device(model: nn.Module, device: str):
        model = model.to(device)

        return model

    def log(self, logs: Dict[str, Any], prediction=False) -> None:
        """
        Log 'logs' on the various objects watching training

        Subclass and override this method to inject custom behavior.

        :param logs: dict
        :param prediction: bool, whether in prediction mode
        :return:
        """
        if not prediction:
            output = {**logs, **{'step': self.state.global_step}}

            if self.state.epoch is not None:
                output['epoch'] = round(self.state.epoch, 2)
        else:
            output = {**logs}
            self.logger.info('Prediction...')

        self.logger.info(json.dumps(output))
        for k, v in output.items():
            if isinstance(v, dict):
                continue
            self.tb_writer.add_scalar(k, v, global_step=self.state.global_step)

        self.state.log_history.append(output)
        self.control = self.callback_handler.on_log(self.args, self.state, self.control, logs)

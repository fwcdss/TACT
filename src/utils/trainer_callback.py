import json
import dataclasses
import numpy as np

from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from argparse import Namespace
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class TrainerState:
    """
    A class contains the 'Trainer' inner state

    <Tip>
    In all this class, one step is to be understood as one update step,
    which may require several forward/backward passes
    </Tip>
    """
    epoch: Optional[float] = None
    global_step: int = 0
    max_steps: int = 0
    num_train_epochs = int = 0
    log_history: List[Dict[str, float]] = None
    best_metric: Optional[float] = None
    best_model_checkpoint: Optional[str] = None

    def __post_init__(self):
        if self.log_history is None:
            self.log_history = []

    def save_to_json(self, json_path: str):
        """
        Save the content of this instance in JSON format

        :param json_path: str
        :return: None
        """
        json_string = json.dumps(dataclasses.asdict(self), indent=2, sort_keys=True) + '\n'
        with open(json_path, 'w', encoding='utf8') as f:
            f.write(json_string)

    @classmethod
    def load_from_json(cls, json_path: str):
        """
        Create an instance from json_path

        :param json_path: str
        :return: instance
        """
        with open(json_path, 'r', encoding='utf8') as f:
            text = f.read()
        return cls(**json.loads(text))


@dataclass
class TrainerControl:
    """
    A class that handles the 'Trainer' control flow,
    This class is used by the 'TrainerCallback' to activate some switches in the traing loop
    """
    should_training_stop: bool = False
    should_epoch_stop: bool = False
    should_save: bool = False
    should_evaluate: bool = False
    should_log: bool = False

    def _new_training(self):
        self.should_training_stop = False

    def _new_trainig(self):
        self.should_epoch_stop = False

    def _new_step(self):
        self.should_save = False
        self.should_evaluate = False
        self.should_log = False


class TrainerCallback:
    """
    A class for objects that will inspect the state of the training loop at some events and take some decisions. At
    each of those events the following arguments are available:

    """

    def on_init_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Event called at the end of the initialization of the :class:`~transformers.Trainer`.
        """
        pass

    def on_train_begin(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Event called at the beginning of training.
        """
        pass

    def on_train_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Event called at the end of training.
        """
        pass

    def on_epoch_begin(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Event called at the beginning of an epoch.
        """
        pass

    def on_epoch_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Event called at the end of an epoch.
        """
        pass

    def on_step_begin(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Event called at the beginning of a training step. If using gradient accumulation, one training step might take
        several inputs.
        """
        pass

    def on_substep_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Event called at the end of substep during gradient accumulation.
        """
        pass

    def on_step_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Event called at the end of a training step. If using gradient accumulation, one training step might take
        several inputs.
        """
        pass

    def on_evaluate(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Event called after an evaluation phase.
        """
        pass

    def on_save(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Event called after a checkpoint save.
        """
        pass

    def on_log(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Event called after logging the last logs.
        """
        pass

    def on_prediction_step(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Event called after a prediction step.
        """
        pass


class CallbackHandler(TrainerCallback):
    """ Internal class that just calls the list of callbacks in order. """

    def __init__(self, callbacks, model, optimizer, lr_scheduler):
        self.callbacks = []
        for cb in callbacks:
            self.add_callback(cb)
        self.model = model
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.train_dataloader = None
        self.eval_dataloader = None

        # if not any(isinstance(cb, DefaultFlowCallback) for cb in self.callbacks):
        #     logger.warn(
        #         "The Trainer will not work properly if you don't have a `DefaultFlowCallback` in its callbacks. You\n"
        #         + "should add one before training with `trainer.add_callback(DefaultFlowCallback). The current list of"
        #         + "callbacks is\n:"
        #         + self.callback_list
        #     )

    def add_callback(self, callback):
        if callback is not None:
            cb = callback() if isinstance(callback, type) else callback
            # cb_class = callback if isinstance(callback, type) else callback.__class__
            # if cb_class in [c.__class__ for c in self.callbacks]:
            #     logger.warn(
            #         f"You are adding a {cb_class} to the callbacks of this Trainer, but there is already one. The current"
            #         + "list of callbacks is\n:"
            #         + self.callback_list
            #     )
            self.callbacks.append(cb)

    def pop_callback(self, callback):
        if isinstance(callback, type):
            for cb in self.callbacks:
                if isinstance(cb, callback):
                    self.callbacks.remove(cb)
                    return cb
        else:
            for cb in self.callbacks:
                if cb == callback:
                    self.callbacks.remove(cb)
                    return cb

    def remove_callback(self, callback):
        if isinstance(callback, type):
            for cb in self.callbacks:
                if isinstance(cb, callback):
                    self.callbacks.remove(cb)
                    return
        else:
            self.callbacks.remove(callback)

    @property
    def callback_list(self):
        return "\n".join(cb.__class__.__name__ for cb in self.callbacks)

    def on_init_end(self, args, state: TrainerState, control: TrainerControl):
        return self.call_event("on_init_end", args, state, control)

    def on_train_begin(self, args, state: TrainerState, control: TrainerControl):
        control.should_training_stop = False
        return self.call_event("on_train_begin", args, state, control)

    def on_train_end(self, args, state: TrainerState, control: TrainerControl):
        return self.call_event("on_train_end", args, state, control)

    def on_epoch_begin(self, args, state: TrainerState, control: TrainerControl):
        control.should_epoch_stop = False
        return self.call_event("on_epoch_begin", args, state, control)

    def on_epoch_end(self, args, state: TrainerState, control: TrainerControl):
        return self.call_event("on_epoch_end", args, state, control)

    def on_step_begin(self, args, state: TrainerState, control: TrainerControl):
        control.should_log = False
        control.should_evaluate = False
        control.should_save = False
        return self.call_event("on_step_begin", args, state, control)

    def on_substep_end(self, args, state: TrainerState, control: TrainerControl):
        return self.call_event("on_substep_end", args, state, control)

    def on_step_end(self, args, state: TrainerState, control: TrainerControl, train_loss: float):
        return self.call_event("on_step_end", args, state, control, train_loss=train_loss)

    def on_evaluate(self, args, state: TrainerState, control: TrainerControl, metrics):
        control.should_evaluate = False
        return self.call_event("on_evaluate", args, state, control, metrics=metrics)

    def on_save(self, args, state: TrainerState, control: TrainerControl):
        control.should_save = False
        return self.call_event("on_save", args, state, control)

    def on_log(self, args, state: TrainerState, control: TrainerControl, logs):
        control.should_log = False
        return self.call_event("on_log", args, state, control, logs=logs)

    def on_prediction_step(self, args, state: TrainerState, control: TrainerControl, dataloader: DataLoader):
        return self.call_event("on_prediction_step", args, state, control, dataloader=dataloader)

    def call_event(self, event, args, state, control, **kwargs):
        for callback in self.callbacks:
            result = getattr(callback, event)(
                args,
                state,
                control,
                model=self.model,
                optimizer=self.optimizer,
                lr_scheduler=self.lr_scheduler,
                train_dataloader=self.train_dataloader,
                eval_dataloader=self.eval_dataloader,
                **kwargs,
            )
            # A Callback can skip the return of `control` if it doesn't change it.
            if result is not None:
                control = result
        return control


class DefaultFlowCallback(TrainerCallback):
    """
    A class that handles the flow of the training loop for logs, evaluation and checkpoints

    """
    def on_step_end(self, args: Namespace, state: TrainerState, control: TrainerControl, **kwargs):
        # Log
        if state.global_step == 1 and args.logging_first_step:
            control.should_log = True
        if args.logging_strategy == 'steps' and state.global_step % args.logging_steps == 0:
            control.should_log = True

        # Evaluate
        if args.evaluation_strategy == 'steps' and state.global_step % args.eval_steps == 0:
            control.should_evaluate = True

        # Save
        if args.save_strategy == 'steps' and args.save_steps > 0 and state.global_step % args.save_steps == 0:
            control.should_save = True

        # End training
        if state.global_step >= state.max_steps:
            control.should_training_stop = True

        return control

    def on_epoch_end(self, args: Namespace, state: TrainerState, control: TrainerControl, **kwargs):
        # Log
        if args.logging_strategy == 'epoch':
            control.should_log = True

        # Evaluate
        if args.evaluation_strategy == 'epoch':
            control.should_evaluate = True

        # Save
        if args.save_strategy == 'epoch':
            control.should_save = True

        return control


class ProgressCallback(TrainerCallback):
    """
    A :class:`~transformers.TrainerCallback` that displays the progress of training or evaluation.
    """

    def __init__(self):
        self.training_bar = None
        self.prediction_bar = None
        self.current_step = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.training_bar = tqdm(total=state.max_steps, position=0, leave=True)
        self.current_step = 0

    def on_step_end(self, args, state, control, train_loss=None, **kwargs):
        self.training_bar.update(state.global_step - self.current_step)
        self.training_bar.set_postfix(loss=train_loss)
        self.current_step = state.global_step

    def on_prediction_step(self, args, state, control, dataloader, **kwargs):
        if self.prediction_bar is None:
            self.prediction_bar = tqdm(total=len(dataloader), position=0, leave=True)
        self.prediction_bar.update(1)

    def on_evaluate(self, args, state, control, **kwargs):
        if self.prediction_bar is not None:
            self.prediction_bar.close()
        self.prediction_bar = None

    def on_log(self, args, state, control, logs=None, **kwargs):
        # if state.is_local_process_zero and self.training_bar is not None:
        #     _ = logs.pop("total_flos", None)
        #     self.training_bar.write(str(logs))
        pass

    def on_train_end(self, args, state, control, **kwargs):
        self.training_bar.close()
        self.training_bar = None


class EarlyStoppingCallback(TrainerCallback):
    """
    A :class:`~transformers.TrainerCallback` that handles early stopping.

    Args:
       early_stopping_patience (:obj:`int`):
            Use with :obj:`metric_for_best_model` to stop training when the specified metric worsens for
            :obj:`early_stopping_patience` evaluation calls.
       early_stopping_threshold(:obj:`float`, `optional`):
            Use with TrainingArguments :obj:`metric_for_best_model` and :obj:`early_stopping_patience` to denote how
            much the specified metric must improve to satisfy early stopping conditions. `

    This callback depends on :class:`~transformers.TrainingArguments` argument `load_best_model_at_end` functionality
    to set best_metric in :class:`~transformers.TrainerState`.
    """

    def __init__(self, early_stopping_patience: int = 1, early_stopping_threshold: Optional[float] = 0.0):
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_threshold = early_stopping_threshold
        # early_stopping_patience_counter denotes the number of times validation metrics failed to improve.
        self.early_stopping_patience_counter = 0

    def check_metric_value(self, args, state, control, metric_value):
        # best_metric is set by code for load_best_model
        operator = np.greater if args.greater_is_better else np.less
        if state.best_metric is None or (
                operator(metric_value, state.best_metric)
                and abs(metric_value - state.best_metric) > self.early_stopping_threshold
        ):
            control.should_save = True
            self.early_stopping_patience_counter = 0
        else:
            self.early_stopping_patience_counter += 1

    def on_train_begin(self, args, state, control, **kwargs):
        assert args.switch.load_best_model_at_end, "EarlyStoppingCallback requires load_best_model_at_end = True"
        assert (
                args.metric_for_best_model is not None
        ), "EarlyStoppingCallback requires metric_for_best_model is defined"
        assert (
                args.evaluation_strategy != 'no'
        ), "EarlyStoppingCallback requires EvaluationStrategy of steps or epoch"

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        metric_to_check = args.metric_for_best_model
        if not metric_to_check.startswith("eval_"):
            metric_to_check = f"eval_{metric_to_check}"
        metric_value = metrics.get(metric_to_check)

        if metric_value is None:
            # logger.warning(
            #     f"early stopping required metric_for_best_model, but did not find {metric_to_check} so early stopping is disabled"
            # )
            return

        self.check_metric_value(args, state, control, metric_value)
        if self.early_stopping_patience_counter >= self.early_stopping_patience:
            control.should_training_stop = True

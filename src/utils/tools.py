import os
import json
import time
import random
import pickle
import logging
import torch
import yaml
import operator
import argparse
import numpy as np

from pathlib import Path
from copy import deepcopy
from argparse import Namespace
from functools import reduce
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).parents[2]


class Obj(object):
    def __init__(self, d):
        self.__dict__.update(d)


def dict_to_obj(d):
    return json.loads(json.dumps(d), object_hook=Obj)


def set_seed(seed):
    """
    Set random seed for all.
    :param seed: int
    :return: None
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def init_logger(path, name):
    """
    Logger initialization
    :param path: str,  save path,
    :param name: str,  file name
    :return: logger
    """

    if not os.path.exists(path):
        os.mkdir(path)

    path_file = os.path.join(path, f"{name}.log")
    if os.path.exists(path_file):
        os.remove(path_file)

    logger = logging.getLogger(__name__)
    if logger.handlers:
        logger.handlers.clear()

    logger.setLevel(level=logging.INFO)
    handler = logging.FileHandler(path_file)
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s - %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    return logger


def init_tb_writer(path):
    """
    Initialize tensorboard writer, if writer already exists, remove it and re-initialize a new one

    :param path: str, log path
    :return: tensorboard writer
    """

    for file in os.listdir(path):
        if file.startswith("events"):
            delete_path = os.path.join(path, file)
            os.remove(delete_path)

    tb_writer = SummaryWriter(log_dir=path)

    return tb_writer


def update_config(args: Namespace, yaml_config: Dict[Any, Any]):
    """
    Update argparser with yaml files

    :param args: Namespace
    :param yaml_config: dict
    """
    for name, value in yaml_config.items():
        if name in args:
            args.__setattr__(name, value)
        else:
            print(f'"{name}" does not exist in config declaration')


def speed_metrics(split, start_time, num_samples=None, num_steps=None):
    """
    Measure and return speed performance metrics

    :param split: str, name to prefix metric
    :param start_time: operation start time
    :param num_samples: number of samples processed
    :param num_steps: numbert of steps processed
    :return: metric contains speed infos
    """
    runtime = time.time() - start_time
    result = {f'{split}_runtime': round(runtime, 4)}
    if num_samples is not None:
        samples_per_second = num_samples / runtime
        result[f'{split}_samples_per_second'] = round(samples_per_second, 3)
    if num_steps is not None:
        steps_per_second = num_steps / runtime
        result[f'{split}_steps_per_second'] = round(steps_per_second, 3)

    return result


def expand_path(path, run_name, mkdir=False):
    """
    Expand path with pathlib

    :param path: str
    :param run_name: str
    :param mkdir: if the path do not exist, whether or not to create path
    :return: ROOT + path or ROOT + path + RUN_NAME
    """
    if path is not None:
        # ~开头的路径需要和ROOT拼接
        if path.startswith('~'):
            if path.endswith('~'):
                # ~开头/结尾的路径需要和ROOT/RUN_NAME拼接
                expanded_path = ROOT / path[1:-1] / run_name
            else:
                # ~开头的路径需要和ROOT拼接
                expanded_path = ROOT / path[1:]
            # 若不存在，创建文件夹
            if mkdir and not os.path.exists(expanded_path):
                os.makedirs(expanded_path)
            return expanded_path
        else:
            return path
    else:
        ValueError(f"Path can not be None.")


def mean_absolute_percentage_error(y_true, y_pred):
    epsilon = np.finfo(np.float64).eps

    mape = np.abs(y_pred - y_true) / np.maximum(np.abs(y_true), epsilon)

    return np.average(mape)


def read_row_text(path, sort=False, stop_list=None):
    with open(path, 'r', encoding='utf8') as infile:
        res = infile.read().strip().split('\n')

    if stop_list:
        res = [item for item in res if item not in stop_list]

    return sorted(res) if sort else res


def manage_path_and_args(args_dict: dict):
    """
    Expand paths in args
    Path will be considered as directory if ended with '/', then makedir will be executed for directories.
    Otherwise, expand path only.

    Transform dict to object

    :param args:
    :return: args
    """
    run_name = args_dict['RUN_NAME']

    for _name in args_dict['NAMES']:
        _sub_args_d = args_dict[_name]
        if _name == 'path':
            path_host = {}
            for k, _path in _sub_args_d.items():
                if isinstance(_path, str):
                    _path_expanded = expand_path(_path, run_name, _path.endswith(('/', '/~')))
                    path_host[k] = str(_path_expanded)
            args_dict[_name] = path_host

    args_obj = dict_to_obj(args_dict)

    return args_obj


def add_path(args: Namespace, model_name: str):
    """
    Mkdir by model_name

    :param args: Namespace
    :param model_name: str
    :return: None
    """
    model_path = os.path.join(args.path.output_dir, model_name)
    result_path = os.path.join(args.path.output_res_dir, model_name)

    if not os.path.exists(model_path):
        os.mkdir(model_path)

    if not os.path.exists(result_path):
        os.mkdir(result_path)

    args.path.output_dir = model_path
    args.path.output_res_dir = result_path

    return args

def read_row_text(path, sort=False, stop_list=None):
    with open(path, 'r', encoding='utf8') as infile:
        res = infile.read().strip().split('\n')

    if stop_list:
        res = [item for item in res if item not in stop_list]

    return sorted(res) if sort else res


def read_pickle(path):
    with open(path, 'rb') as infile:
        res = pickle.load(infile)

    return res


def save_pickle(path, data, name):
    output_path = os.path.join(path, f'{name}.pkl')
    with open(output_path, 'wb') as handle:
        pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)


def softmax(x: np.array):
    """
    Softmax func

    :param x: np.array
    :return: x: np.array
    """
    z = x - max(x)
    return np.exp(z) / np.sum(np.exp(z))


def sigmoid(x: np.array):
    """
    Sigmoid func.

    :param x: np.array
    :return: x: np.array
    """
    return 1 / (1 + np.exp(-x))


def unpack_operation_info(info_set):
    op_2_info = []
    for op_info in info_set:
        for name_and_feature, params in vars(op_info).items():
            op_name, feature_cols_index = name_and_feature.strip().split('|')

            op_2_info.append((op_name, feature_cols_index, vars(params) if params is not None else {}))

    return op_2_info


class MeanValueHost:
    def __init__(self, args):
        self.turn_on = args.switch.do_predict
        self.host = defaultdict(list)

    def update(self, data):
        if self.turn_on:
            if isinstance(data, dict):
                for name, score in data.items():
                    self.host[name].append(round(score, 4))
            else:
                ValueError("inputs need to be a dictionary")

    def log(self, path):
        if self.turn_on:
            with open(os.path.join(path, 'final_result.txt'), 'w', encoding='utf8') as outfile:
                for name, scores in self.host.items():
                    out_str = f'{name}: {str(scores)}\n'
                    outfile.write(out_str)
                outfile.write('-----------\n')
                for name, scores in self.host.items():
                    out_str = f'{name}: {str(round(np.mean(scores), 4))}\n'
                    outfile.write(out_str)


def get_from_dict(target_dict, key_path_list):
    """
    Get value from a dict gien a path of keys
    e.g,
        d = {'a': {'b': {'c': 4}}}
        res = get_from_dict(d, ['a', 'b', 'c'])
        res -> 4

    :param target_dict:
    :param key_path_list:
    :return:
    """
    return reduce(operator.getitem, key_path_list, target_dict)


def set_in_dict(target_dict, key_path_list, value):
    """
    Set value in target_dict given a path of keys
    e.g,
        d = {'a': {'b': {'c': 4}}}
        set_in_dict(d, ['a', 'b', 'c'], 10)
        d -> {'a': {'b': {'c': 10}}}

    :param target_dict:
    :param key_path_list:
    :param value:
    :return:
    """
    get_from_dict(target_dict, key_path_list[:-1])[key_path_list[-1]] = value


def update_config_with_grid(args: object, grid: dict):
    """
    Update config with grid from GridSearch

    :param args: Namespace
    :param grid: dict
    :return:
    """
    for name, value in grid.items():
        if ',' not in name:
            args[name] = value
        else:
            k_list = name.strip().split(',')
            name_args_str, key_path_list = k_list[0], k_list[1:]

            target_dict = args[name_args_str]
            set_in_dict(target_dict, key_path_list, value)

            args[name_args_str] = target_dict

    return args

def read_parser():
    parser = argparse.ArgumentParser()

    # load config from yaml
    parser.add_argument('--yaml_config_path', type=str,
                        help='path for yaml configuration.')

    args = parser.parse_args()

    with open(args.yaml_config_path, 'r', encoding='utf8') as infile:
        yaml_config = yaml.safe_load(infile)

    return yaml_config


def initialization(args):
    # backup args for logging
    args_backup = deepcopy(args)

    # expand path
    args = manage_path_and_args(args)

    # save config to logging dir
    with open(os.path.join(args.path.logging_dir, 'config'), 'w', encoding='utf8') as f:
        f.write(str(args_backup))

    # if args.do_eval is False and args.evaluation_strategy != 'no':
    #     args.do_eval = True

    # if args.switch.do_predict is False and args.path.load_model_path is not None:
    #     args.do_predict = True

    # if hasattr(args.path, 'load_model_path'):
    #     print('load_model_path exists, training will be skipped')
    #     args.switch.do_train = False

    print('\n')

    # set cuda visible devices
    assert isinstance(args.cuda_visible_devices, str), 'cuda_visible_devices must be str'
    os.environ['CUDA_VISIBLE_DEVICES'] = args.cuda_visible_devices

    # check seed config
    if args.switch.do_train is False and args.switch.do_eval is False and isinstance(args.seed, list):
        args.seed = args.seed[0]
        print('find multiple seed on test only mode, keep only the first seed')

    if isinstance(args.seed, (float, int)):
        args.seed = [args.seed]

    if args.switch.do_train is False and args.switch.do_eval is True:
        raise ValueError('do_eval can not be True if do_train is False')

    if args.switch.do_train is False and args.switch.do_eval is False and args.switch.do_predict is False:
        raise ValueError('do_train, do_eval and do_predict can not be False at the same time')

    if args.switch.use_pretrained_scaler is True and not hasattr(args.path, 'pretrained_scaler_path'):
        raise ValueError('use_pretrained_scaler is True, but can not find pretrained_scaler_path is args')

    if args.evaluation_strategy == 'steps' and (args.eval_steps is None or args.eval_steps <= 0):
        if args.logging_steps > 0:
            print(f"using 'logging_steps' to initialize 'eval_steps' to {args.logging_steps}")
            args.eval_steps = args.logging_steps
        else:
            raise ValueError(
                f"evaluation strategy {args.evaluation_strategy} requires either non-zero --eval_steps or"
                "--logging_steps"
            )

    if args.logging_strategy == 'steps' and args.logging_steps <= 0:
        raise ValueError(f"logging strategy {args.logging_strategy} requires non-zero --logging_steps")

    if args.switch.load_best_model_at_end:
        if args.evaluation_strategy != args.save_strategy:
            raise ValueError(
                "--load_best_model_at_end requires the save and eval strategy to match"
            )
        if args.evaluation_strategy == 'steps':
            if not args.switch.disable_early_stopping:
                if args.save_steps != args.eval_steps:
                    raise ValueError(
                        "early stopping requires the saving steps to be equal to the evaluation"
                    )
            elif args.save_steps % args.eval_steps != 0:
                raise ValueError(
                    "--load_best_model_at_end requires the saving steps to be a round multiple of the evaluation"
                )

    if not args.switch.disable_early_stopping:
        if args.switch.do_train and not args.switch.do_eval:
            raise ValueError(
                "early_stopping requires do_eval=True"
            )
        if args.early_stop_patience < 1:
            raise ValueError(
                "early_stop_patience need to be greater than 1"
            )

    if not args.switch.disable_early_stopping and args.early_stop_patience < 1:
        raise ValueError(
            "early_stop_patience need to be greater than 1"
        )

    if args.metric_for_best_model is None:
        args.metric_for_best_model = 'loss'
    if args.greater_is_better is None and args.metric_for_best_model is not None:
        args.greater_is_better = args.metric_for_best_model not in ['loss', 'eval_loss']

    assert 1 >= args.warmup_ratio >= .0, 'warmup_ratio must be in [0, 1]'
    assert args.warmup_ratio >= 0, 'warmup_step must be equal or greater than 0'

    args.device = torch.device("cuda") if torch.cuda.is_available() and args.switch.use_cuda else torch.device("cpu")

    return args

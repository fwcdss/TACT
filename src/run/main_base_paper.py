#!/usr/bin/env python #
# -*- coding: utf-8 -*-
#
# Copyright (c) 2024 fwyy.com, Inc. All Rights Reserved
#
"""
# Power by YunXING 2024/7/10 10:05
# File: main_base.py
# Description:
"""
# 系统内置引用
import os
import sys
from pathlib import Path

ROOT = Path(os.path.abspath(__file__)).parents[2]
sys.path.append(str(ROOT))

# 第三方库引入
import json
import warnings
import numpy as np
from copy import deepcopy
from tqdm import tqdm
from sklearn.model_selection._search import ParameterGrid

# 业务引入
from src.utils.tools import set_seed, MeanValueHost, save_pickle, read_parser, initialization, update_config_with_grid
from src.dataloader.wdp_base_dataloader_paper import WdpBaseDataLoader
from src.trainer.wdp_base_trainer_paper import WdpBaseTrainer
from models.transformer_base import CausalTransformerBase
from references.setting import LABEL_MAP

# 忽略warnings
warnings.filterwarnings('ignore')


def main():
    args = read_parser()

    args = initialization(args)

    value_host = MeanValueHost(args)
    # run with multiple seed
    seed_candidates = deepcopy(args.seed)
    for _seed in seed_candidates:
        args.seed = _seed

        res = run(args)
        if res is None:
            continue

        value_host.update(res['test']['metrics'])
        # save result from single seed
        save_pickle(path=args.path.output_res_dir, data=res, name=f'seed_{args.seed}')

    value_host.log(args.path.logging_dir)


def main_grid_search(parameters):
    # create grid
    param_grid_iter = ParameterGrid(parameters)

    # read config
    args = read_parser()
    # turn off tqdm
    args['switch']['disable_tqdm'] = True
    # turn on do_train
    args['switch']['do_train'] = True

    assert args['switch']['do_predict'] is True, 'do_predict must be True'

    run_name_ori = args['RUN_NAME']
    result_dict = {}
    for i, _grid in enumerate(tqdm(param_grid_iter)):
        # copy args
        args_copy = deepcopy(args)

        # set run_name, in order to create specific folder
        args_copy['RUN_NAME'] = f'{run_name_ori}_grid_search/iter_{i}'

        # update args with grid search parameters
        args_grid = update_config_with_grid(args_copy, _grid)

        # init args
        args_grid = initialization(args_grid)

        value_host = MeanValueHost(args_grid)
        seed_candidates = deepcopy(args_grid.seed)
        for _seed in seed_candidates:
            args_grid.seed = _seed
            res = run(args_grid)
            if res is None:
                raise Exception('result is None')

            value_host.update(res['metrics'])

        # calculate mean value of metric
        metric_mean_dict = {k: round(np.mean(scores), 4) for k, scores in value_host.host.items()}

        result_dict[i] = {
            'grid': _grid,
            'result': metric_mean_dict,
        }

    # save final result
    path_output_str = ROOT / f'logs/{run_name_ori}_grid_search/grid_search_result.json'
    with open(path_output_str, 'w', encoding='utf8') as f:
        json.dump(result_dict, f)


def run(args):
    set_seed(args.seed)

    # 标签映射
    args.task_params.label_map = LABEL_MAP

    # load data
    dataloader = WdpBaseDataLoader(args=args)
    df_train = dataloader.load_data(args.path.train_data)
    df_eval = dataloader.load_data(args.path.eval_data)
    df_test = dataloader.load_data(args.path.test_data)
    # preprocess
    train_set, eval_set, test_set = dataloader.preprocess(df_train, df_eval, df_test, args.feature_engine)
    # convert to dataloader
    train_dataloader = dataloader.build(train_set, mode='train')
    eval_dataloader = dataloader.build(eval_set, mode='eval')
    test_dataloader = dataloader.build(test_set, mode='test')

    # model
    model = CausalTransformerBase(args)

    # train
    trainer = WdpBaseTrainer(
        args=args,
        model=model,
        train_dataloader=train_dataloader,
        eval_dataloader=eval_dataloader,
        optimizer=None,
        scheduler=None,
    )

    if args.switch.do_train:
        best_model = trainer.train()
    else:
        best_model = trainer.load_model(args.path.pretrained_model_path)

    if args.switch.do_predict:
        res_train = trainer.predict(best_model, train_dataloader)
        res_eval = trainer.predict(best_model, eval_dataloader)
        res_test = trainer.predict(best_model, test_dataloader)

        return {
            'train': res_train,
            'eval': res_eval,
            'test': res_test
        }


if __name__ == '__main__':
    # 训练、预测
    main()

    # grid search调参
    # parameters = {
    #     'model_params,dense_dim': [64, 128],
    #     'model_params,num_layers': [2, 3],
    # }
    # main_grid_search(parameters)


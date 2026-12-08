#!/usr/bin/env python #
# -*- coding: utf-8 -*-
#
# Copyright (c) 2024 fwyy.com, Inc. All Rights Reserved
#
"""
# Power by YunXING 2024/7/10 10:15
# File: wdp_base_dataloader.py
# Description:
"""
# 系统内置引用
import os
import sys
from pathlib import Path

ROOT = Path(os.path.abspath(__file__)).parents[2]
sys.path.append(str(ROOT))


# 第三方库引入
import torch
from torch.nn.utils.rnn import pad_sequence
import pandas as pd
from typing import Union, Dict
from pandas import DataFrame
from copy import deepcopy


# 业务引入
from src.utils.tools import read_row_text
from src.dataloader.basic_dataloader import BasicDataLoader, BasicDataset
from src.feature_engine.feature_engine import FeatureEngine
from src.utils.warfarin_data_processor.setting import WARD_TARGET


class WdpBaseInrDataLoader(BasicDataLoader):
    """
    dataloader deep-learning for inr prediction
    """

    def __init__(self, args):
        super(WdpBaseInrDataLoader, self).__init__(args)
        # 读取需要删除的列
        col_to_del_list = read_row_text(args.path.columns_to_delete_path)
        # 读取 新添加药物的列
        col_new_med = read_row_text(args.path.columns_new_med_path)

        # 若添加新药，低分子肝素等，则不需要删除对应列
        if args.switch.add_new_med:
            stop_lst = col_to_del_list
        else:
            stop_lst = list(set(col_to_del_list + col_new_med))

        # 读取需要shift的列
        col_to_shift = read_row_text(args.path.columns_to_shift_path)

        # 读取连续、离散和布尔类型的列名，用于标准化
        col_continuous_lst = read_row_text(args.path.columns_continuous_path, stop_list=stop_lst)
        col_discrete_lst = read_row_text(args.path.columns_discrete_path, stop_list=stop_lst)
        col_binary_lst = read_row_text(args.path.columns_binary_path, stop_list=stop_lst)

        # 读取时序特征和静态特征列，用于模型建模
        col_rnn_lst = read_row_text(args.path.columns_rnn_path, stop_list=stop_lst)
        col_dense_lst = read_row_text(args.path.columns_dense_path, stop_list=stop_lst)

        # 人工构造的特征，列名添加到reference
        if args.switch.use_personalized_features:
            # col_to_shift += ['diff_dosage']

            col_continuous_lst += ['gap_lower', 'gap_upper', 'diff_dosage']
            col_discrete_lst += ['trend', 'ward']

            col_rnn_lst += ['gap_lower', 'gap_upper', 'trend', 'diff_dosage', 'ward']

        # 整合
        self.feature_config = {
            'columns_to_shift': col_to_shift,

            'columns_continuous': col_continuous_lst,
            'columns_discrete': col_discrete_lst,
            'columns_binary': col_binary_lst,

            'columns_rnn': col_rnn_lst,
            'columns_dense': col_dense_lst,

            'feature_list': col_discrete_lst + col_continuous_lst + col_binary_lst,
        }

        # 模型参数赋值
        args.model_params.transformer.input_size = len(col_rnn_lst)
        args.model_params.dense.input_size = len(col_dense_lst)

        args.model_params.output_size = 1

        self.col_new_med = col_new_med
        self.args = deepcopy(args)

    def load_data(self, path: str) -> DataFrame:
        """
        Load data

        :params: path
        :return: DataFrame
        """
        df = pd.read_pickle(path)

        # 过滤使用低分子肝素的患者
        if self.args.switch.filter_lmh_patient:
            assert self.args.switch.add_new_med is False, "add_new_med needs to be False when filter_lmh_patient is True"
            df['use_lmh'] = df.apply(lambda x: int(x[self.col_new_med].sum() > 0), axis=1)
            hisidb_to_delete = df[df['use_lmh'] == 1].hisidb.unique()
            df = df[~df.hisidb.isin(hisidb_to_delete)]

        return df

    def preprocess(self, df_train, df_eval=None, df_test=None, operation_info=None):
        df_train = self._preprocess(df_train)
        df_eval = self._preprocess(df_eval)
        df_test = self._preprocess(df_test)

        feature_engine = FeatureEngine(
            args=self.args,
            operation_info=operation_info,
            feature_config=deepcopy(self.feature_config),
            train_dataset=df_train,
            eval_dataset=df_eval,
            test_dataset=df_test,
        )
        if self.args.switch.use_pretrained_scaler:
            train_dataset, eval_dataset, test_dataset = feature_engine.apply_with_pretrained_scaler(self.args.path.pretrained_scaler_path)
        else:
            train_dataset, eval_dataset, test_dataset = feature_engine.apply()

        return train_dataset, eval_dataset, test_dataset

    def _preprocess(self, data: Union[DataFrame, None]) -> Union[DataFrame, None]:
        """
        Data preprocess before feature engineering

        :param data:
        :return: processed dataframe
        """
        # 复制标签列为label并映射到离散标签
        data['label'] = data[self.args.task_params.label_name]

        # personalized feature and shift columns
        df = self._group_process(data)

        # 保留的列=特征列+信息列+label
        columns_to_keep = self.feature_config['feature_list'] + self.args.task_params.columns_additional + ['label']
        df = df.loc[:, columns_to_keep]

        return df

    def _group_process(self, df):
        df_host = []
        for hisidb, df_sub in df.groupby(self.args.task_params.col_hisidb, as_index=False):
            # 生成日期列
            df_sub.execute_time_date = pd.to_datetime(df_sub.execute_time_date)
            df_sub.sort_values('execute_time_date', inplace=True)

            # 添加人工构造特征
            if self.args.switch.use_personalized_features:
                df_sub = self._personalized_feature(df_sub)

            # reverse shift label (inr)
            df_sub['label'] = df_sub['label'].shift(-1)
            # shift columns
            columns_to_shift = self.feature_config['columns_to_shift']
            df_sub[columns_to_shift] = df_sub[columns_to_shift].shift()
            # fillna shift
            df_sub.fillna({col: -1. for col in columns_to_shift + ['diff_dosage', 'label']}, inplace=True)

            # delete last day
            df_sub = df_sub.iloc[:-1, :]

            df_host.append(df_sub)

        df_shift = pd.concat(df_host, axis=0)
        df_shift.reset_index(drop=True, inplace=True)

        return df_shift

    def _personalized_feature(self, df):
        """
        人工构造特征
        """
        df['inr_upper'] = 2.5
        df['inr_lower'] = 1.8

        # 计算INR的趋势
        inr = df['5211'].values
        trend = []
        for i, item in enumerate(inr):
            # 保持不变 0
            if i == 0 or item == inr[i - 1]:
                trend.append(.0)
                continue
            # 上升趋势 1
            elif item > inr[i - 1]:
                trend.append(1.)
            # 下降趋势 2
            else:
                trend.append(2.)

        # 计算INR和上下限的差距
        inr_upper = df['inr_upper'].values[0]
        inr_lower = df['inr_lower'].values[0]
        gap_lower = [inr_lower - item for item in inr]
        gap_upper = [inr_upper - item for item in inr]

        # 转换病区
        wards = [1. if ward in WARD_TARGET else 0 for ward in df.ward.values]

        df['trend'] = trend
        df['gap_lower'] = gap_lower
        df['gap_upper'] = gap_upper
        df['ward'] = wards

        # 计算华法林药量和前一天的差值
        df['diff_dosage'] = df['drug_dosage'].diff(periods=1)

        return df

    def build(self, data: Dict, mode: str) -> torch.utils.data.DataLoader:
        data_df = data['original_df']

        dataset = Dataset(
            data=[df for _, df in data_df.groupby(self.args.task_params.col_hisidb, as_index=False)],
            feature_config=self.feature_config,
        )
        data_loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.args.batch_size,
            shuffle=self.args.switch.shuffle if mode == 'train' else False,
            collate_fn=collate_fn,
            pin_memory=True,
        )

        return data_loader


class Dataset:
    """
    Iterable dataset for training, tokenize text and conver it to tensor

    """

    def __init__(self, data, feature_config: dict):
        self.data = data
        self.feature_config = feature_config

    def __len__(self):
        return len(self.data)

    def _preprocess(self, df):
        df = df.sort_values(by=['execute_time_date'])

        x_rnn = df.loc[:, self.feature_config['columns_rnn']].values
        x_dense = df.loc[:, self.feature_config['columns_dense']].values[0]

        y = df.loc[:, 'label'].values

        return x_rnn, x_dense, y

    def __getitem__(self, index):
        inputs_rnn, inputs_dense, labels = self._preprocess(self.data[index])

        return {
            'inputs_rnn': torch.tensor(inputs_rnn, dtype=torch.float32),
            'inputs_dense': torch.tensor(inputs_dense, dtype=torch.float32),
            'lengths': inputs_rnn.shape[0],
            'labels': torch.tensor(labels, dtype=torch.float32),
        }


def collate_fn(batch):
    lengths = [item['lengths'] for item in batch]

    # Transformer inputs
    pad_x_rnn = pad_sequence([item['inputs_rnn'] for item in batch], batch_first=True)

    # FFN inputs
    x_dense = torch.stack([item['inputs_dense'] for item in batch], dim=0)

    # Label
    pad_y = pad_sequence([item['labels'] for item in batch], batch_first=True)

    return {
        'inputs_rnn': pad_x_rnn,
        'inputs_dense': x_dense,
        'lengths': lengths,
        'labels': pad_y,
    }

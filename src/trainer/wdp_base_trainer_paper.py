#!/usr/bin/env python #
# -*- coding: utf-8 -*-
#
# Copyright (c) 2024 fwyy.com, Inc. All Rights Reserved
#
"""
# Power by YunXING 2024/7/10 9:39
# File: wdp_base_trainer.py
# Description:
"""
# 系统内置引用
import os
import sys
from pathlib import Path

ROOT = Path(os.path.abspath(__file__)).parents[2]
sys.path.append(str(ROOT))

# 第三方库引入
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, mean_absolute_error, mean_squared_error

# 业务引入
from src.trainer.basic_trainer import BasicTrainer


class WdpBaseTrainer(BasicTrainer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.label_to_dosage = {v:k for k, v in self.args.task_params.label_map.items()}

    def compute_metrics(self, y_predict: np.array, y_true: np.array):
        # 标签 -> 药量
        golden_array = np.array([self.label_to_dosage[item] for item in y_true])

        # logits -> 药量
        y_pred_idx = np.argmax(y_predict, axis=-1)
        pred_array = np.array([self.label_to_dosage[item] for item in y_pred_idx])

        # 停药相关评估
        f1_stop = f1_score(golden_array == 0, pred_array == 0)
        sensitivity_stop = recall_score(golden_array == 0, pred_array == 0)
        specificity_stop = recall_score(golden_array != 0, pred_array != 0)

        # 药量相关评估
        idx_not_zero = golden_array != 0
        pred_not_zero_array = pred_array[idx_not_zero]
        golden_not_zero_array = golden_array[idx_not_zero]

        # dosage exact match
        acc_0 = np.sum(pred_not_zero_array == golden_not_zero_array) / len(pred_not_zero_array)
        # dosage match +-0.75mg
        acc_1 = np.sum([1 if _gold - 0.75 <= _pred <= _gold + 0.75 else 0 for _pred, _gold in
                        zip(pred_not_zero_array, golden_not_zero_array)]) / len(pred_not_zero_array)
        # dosage match +-1.5mg
        acc_2 = np.sum([1 if _gold - 1.5 <= _pred <= _gold + 1.5 else 0 for _pred, _gold in
                        zip(pred_not_zero_array, golden_not_zero_array)]) / len(pred_not_zero_array)
        # dosage match +- 20%
        acc_20 = np.sum([1 if _gold * 0.8 <= _pred <= _gold * 1.2 else 0 for _pred, _gold in
                        zip(pred_not_zero_array, golden_not_zero_array)]) / len(pred_not_zero_array)
        # dosage mae
        mae = mean_absolute_error(golden_not_zero_array, pred_not_zero_array)
        # dosage mse
        mse = mean_squared_error(golden_not_zero_array, pred_not_zero_array)
        # dosage rmse
        rmse = np.sqrt(mse)

        return {
            "f1_stop": round(float(f1_stop*100), 2),
            "sensitivity_stop": round(float(sensitivity_stop*100), 2),
            "specificity_stop": round(float(specificity_stop*100), 2),
            "acc_0": round(float(acc_0*100), 2),
            "acc_1": round(float(acc_1*100), 2),
            "acc_2": round(float(acc_2*100), 2),
            "acc_20": round(float(acc_20*100), 2),
            "mae": round(float(mae), 2),
            "mse": round(float(mse), 2),
            "rmse": round(float(rmse), 2),
        }

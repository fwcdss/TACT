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
import torch
import torch.nn as nn
from typing import Any, Dict, Optional, Union
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

# 业务引入
from src.trainer.basic_trainer import BasicTrainer


class WdpBaseInrTrainer(BasicTrainer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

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

    def compute_metrics(self, y_predict: np.array, y_true: np.array):
        # inr mae
        mae = mean_absolute_error(y_true, y_predict)

        # inr mse
        mse = mean_squared_error(y_true, y_predict)

        return {
            "mse": round(float(mse), 3),
            "mae": round(float(mae), 3),
        }

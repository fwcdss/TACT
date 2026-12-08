#!/usr/bin/env python3
#-*- coding:utf8 -*-
################################################################################
#
# Copyright (c) 2024 fwyy.com, Inc. All Rights Reserved
#
################################################################################
"""
# Power by zhangzheng 2024-03-27 15:56:32
# File: wdp_preprocess_utils.py
# Description: 文件读取相关
"""
import pickle
import json
from typing import Union, Dict, List


class FileIO:
    @staticmethod
    def save_data_as_json(path_to_save: str, data: Union[Dict, List]) -> None:
        """
        Save data as json.
        """
        with open(path_to_save, 'w', encoding='utf8') as f:
            json.dump(data, f, ensure_ascii=False, indent=4, default=int)

    @staticmethod
    def load_json(path_to_load: str) -> dict:
        """
        Load json file.
        """
        with open(path_to_load, 'r') as f:
            res = json5.load(f)

        return res

    @staticmethod
    def read_row_text(path, sort=False, stop_list=None):
        with open(path, 'r', encoding='utf8') as infile:
            res = infile.read().strip().split('\n')

        if stop_list:
            stop_set = set(stop_list)
            res = [item for item in res if item not in stop_set]

        return sorted(res) if sort else res

    @staticmethod
    def save_row_text(path, data):
        with open(path, 'w', encoding='utf8') as f:
            f.write(data)
            
    @staticmethod
    def read_pickle(path):
        with open(path, 'rb') as infile:
            res = pickle.load(infile)

        return res

    @staticmethod
    def save_pickle(path, data, name):
        output_path = os.path.join(path, f'{name}.pkl')
        with open(output_path, 'wb') as handle:
            pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)

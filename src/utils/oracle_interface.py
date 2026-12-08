#!/usr/bin/env python #
# -*- coding: utf-8 -*-
#
# Copyright (c) 2024 fwyy.com, Inc. All Rights Reserved
#
"""
# Power by YunXING 2024/2/18 08:46
# File: oracle_interface.py
# Description: oracle数据库交互
"""
# 系统内置引用（原生）
import os
import sys
import datetime
from pathlib import Path

ROOT = Path(os.path.abspath(__file__)).parents[2]
sys.path.append(str(ROOT))

# 第三方库引入（开源类）
import pandas as pd

# 业务引入
# sys.path.append(CUR_DIR + '/../utils/oracle/')
from src.utils.oracle.oracle_utils import OracleUtils


class WdpOracleInterface(object):
    """
    Oracle数据库交互类

    """
    def __init__(self, path: str, env: str):
        self.oracle_conn_obj = OracleUtils(
            config_path=path,
            env=env,
        )

    def get(self, sql: str, table_name: str):
        """
        读取数据

        :param hisidb: str, 患者唯一标识
        :param table_name: str, 数据库名称
        :return: dict
        """
        try:
            res_df = self.oracle_conn_obj.select_from_database(sql=sql, table_name=table_name)

            return res_df
        except Exception as e:
            print(e)

    def put(self, data: pd.DataFrame, table_name: str):
        """
        写入数据

        :param data: dataframe, 需要落库的数据
        :param table_name: str, 数据库名称
        :return:
        """
        try:
            self.oracle_conn_obj.insert_to_database(df_data=data, table_name=table_name)
        except Exception as e:
            print(e)


if __name__ == '__main__':
    path = CUR_DIR + '/../../wdp_conf/wdp_conn_oracle.ini'
    name = 'REAL'

    conn_obj = WdpOracleInterface(path, name)

    import json
    import numpy as np

    oracle_data_df = pd.DataFrame({
        'HISIDB': [str(123456)],
        'KAFKA_MSG_INFO': [json.dumps({'a': 1}, ensure_ascii=False)],
        'PREDICT_TIME': [datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
        'RESULT': [json.dumps({'b': 2}, ensure_ascii=False)],
        'FEATURE': [np.nan],
        'PREDICT': [np.nan],
        'EXPAND_INFO': ['TEST'],
    })

    conn_obj.put(oracle_data_df, 'CCD_DSS_WDP_MODEL_LOG')

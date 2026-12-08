#!/usr/bin/env python #
# -*- coding: utf-8 -*-
#
# Copyright (c) 2024 fwyy.com, Inc. All Rights Reserved
#
"""
# Power by YunXING 2024/3/20 14:15
# File: parsers.py
# Description:
"""
# 系统内置引用（原生）
import os
import sys

CUR_DIR = os.path.abspath(os.path.dirname(__file__))

# 第三方库引入（开源类）
import re
import json
import pandas as pd
from pathlib import Path
from copy import deepcopy

parent_path = Path(os.path.abspath(__file__)).parents[1]
sys.path.append(str(parent_path / 'time_converter'))

# 业务引入
# from TimeNormalizer import TimeNormalizer


cancel_kw = ['停', '暂', '取消', '不执行']
modify_kw = ['调', '改', '加至', '加为', '减至', '减为', '减量至', '减量为', '加量至', '加量为', '暂调']
pattern_dosage = re.compile(r'\d+\.?\d*mg')

# tn = TimeNormalizer()


def time_conversion(s, time_base):
    """
    可修改医嘱中抽取：执行方式，日期，药量

    :param s: string
    :param time_base: datatime
    :return:
    """

    parse_res_today = json.loads(tn.parse(target='今天', timeBase=time_base))['timestamp']
    parse_res_tomorrow = json.loads(tn.parse(target='明天', timeBase=time_base))['timestamp']

    # 删除信息避免TimeNormalizer识别错误
    s = re.sub('\d+\.?\d*毫克', '', s)   # 删除药量
    s = re.sub(r'\d+\.?\d*mg', '', s)   # 删除药量

    if '今明两日' in s:
        today = deepcopy(parse_res_today)
        tomorrow = deepcopy(parse_res_tomorrow)
        return [pd.to_datetime(today), pd.to_datetime(tomorrow)]

    res_time_parse = tn.parse(target=s, timeBase=time_base)
    res = json.loads(res_time_parse)

    if 'error' in res:
        if '明' in s:
            res = deepcopy(parse_res_tomorrow)
        else:
            res = deepcopy(parse_res_today)

        return pd.to_datetime(pd.to_datetime(res).date())
    elif 'timespan' in res:
        dt_list = set(res['timespan'])

        return [pd.to_datetime(pd.to_datetime(item).date()) for item in dt_list]
    elif 'timestamp' in res:
        dt = res['timestamp']

        return pd.to_datetime(pd.to_datetime(dt).date())
    else:
        raise Exception()


def modify_order_parser_warfarin(x):
    """
    提取 华法林 可修改医嘱中的医嘱类型和药量

    :param x: string, 可修改医嘱
    :return: 医嘱类型:0->stop, 1->modify， 药量
    """
    try:
        def _find_dosage(s):
            dosages = pattern_dosage.findall(s)

            if len(dosages) == 1:
                return float(dosages[0].replace('mg', ''))
            else:
                return float(dosages[-1].replace('mg', ''))

        x = x.strip().replace('毫克', 'mg')

        # 特殊情况
        if '用1/3片' in x:
            return 1, 1.0
        if '半片口服' in x:
            return 1, 1.5

        # 改
        if '增加' in x and '为' in x:
            dosage = _find_dosage(x)
            return 1, dosage

        for kw in modify_kw:
            if kw in x:
                dosage = _find_dosage(x)
                return 1, dosage

        # 停
        for kw in cancel_kw:
            if kw in x:
                return 0, .0

        # 改
        if '服用' in x or '口服' in x:
            dosage = _find_dosage(x)
            return 1, dosage

        return None, None
    except:
        return None, None


def modify_order_parser_vitamin(x):
    """
    提取 维生素k 可修改医嘱中的医嘱类型和药量

    :param x: string, 可修改医嘱
    :return: 医嘱类型:0->stop, 1->modify， 药量
    """
    if '泵入' in x:
        return 1, 0
    elif '暂停' in x:
        return 0, 0
    else:
        return None, None


def modify_order_parser_dicynone(x):
    """
    提取 止血敏 可修改医嘱中的医嘱类型和药量

    :param x: string, 可修改医嘱
    :return: 医嘱类型:0->stop, 1->modify， 药量
    """
    if '泵入' in x:
        return 1, 0
    else:
        return None, None


def modify_order_parser_pamba(x):
    """
    提取 止血芳酸 可修改医嘱中的医嘱类型和药量

    :param x: string, 可修改医嘱
    :return: 医嘱类型:0->stop, 1->modify， 药量
    """
    if '泵入' in x:
        return 1, 0
    else:
        return None, None


def modify_order_parser_human_fibrinogen(x):
    """
    提取 人纤维蛋白原 可修改医嘱中的医嘱类型和药量

    :param x: string, 可修改医嘱
    :return: 医嘱类型:0->stop, 1->modify， 药量
    """
    if '输入' in x:
        return 1, 0
    else:
        return None, None


def modify_order_parser_heparin_sodium_injection(x):
    """
    提取 肝素钠注射液 可修改医嘱中的医嘱类型
    :param x: string, 可修改医嘱
    :return: 医嘱类型:0->stop, 1->modify， 药量
    """
    if '停' in x:
        return 0, 0
    elif '调' in x or '继续' in x:
        return 1, 0
    else:
        return None, None


def modify_order_parser_enoxaparin_sodium_injection(x):
    """
    提取 依诺肝素钠注射液 可修改医嘱中的医嘱类型
    :param x: string, 可修改医嘱
    :return: 医嘱类型:0->stop, 1->modify， 药量
    """
    if '停' in x:
        return 0, 0
    elif '调' in x or '继续' in x:
        return 1, 0
    else:
        return None, None


def modify_order_parser_fondaparinux_injection(x):
    """
    提取 磺达肝癸钠注射液 可修改医嘱中的医嘱类型
    :param x: string, 可修改医嘱
    :return: 医嘱类型:0->stop, 1->modify， 药量
    """
    if '停' in x:
        return 0, 0
    elif '调' in x or '继续' in x:
        return 1, 0
    else:
        return None, None


def modify_order_parser_clexane(x):
    """
    提取 克赛 可修改医嘱中的医嘱类型
    :param x: string, 可修改医嘱
    :return: 医嘱类型:0->stop, 1->modify， 药量
    """
    if '停' in x:
        return 0, 0
    elif '调' in x or '继续' in x:
        return 1, 0
    else:
        return None, None


def modify_order_parser_clopidogrel_tablet(x):
    """
    提取 硫酸氢氯吡格雷片 可修改医嘱中的医嘱类型
    :param x: string, 可修改医嘱
    :return: 医嘱类型:0->stop, 1->modify， 药量
    """
    if '停' in x:
        return 0, 0
    elif '调' in x or '继续' in x:
        return 1, 0
    else:
        return None, None
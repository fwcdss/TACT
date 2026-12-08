#!/usr/bin/env python #
# -*- coding: utf-8 -*-
#
# Copyright (c) 2024 fwyy.com, Inc. All Rights Reserved
#
"""
# Power by YunXING 2024/4/22 15:46
# File: tools.py
# Description:
"""
# 系统内置引用（原生）
import os

# 第三方库引入（开源类）
import json
import re
import math
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from copy import deepcopy

# 业务引入
# from src.utils.time_converter.TimeNormalizer import TimeNormalizer

WGT_COL = 'weight'
HGT_COL = 'height'
AGE_COL = 'age'

# tn = TimeNormalizer()


def time_conversion_trial(s):
    """
    可修改医嘱中抽取日期，纯规则

    :param s: string
    :return:
    """
    today = pd.to_datetime(datetime.today().date().strftime("%Y-%m-%d %H:%M:%S"))
    tomorrow = pd.to_datetime((datetime.today() + timedelta(1)).date().strftime("%Y-%m-%d %H:%M:%S"))

    if '今明两日' in s:
        return [today, tomorrow]
    elif '明' in s:
        return tomorrow
    else:
        return today



def time_conversion(s, time_base):
    """
    可修改医嘱中抽取日期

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


def is_alternate(nums):
    assert len(nums) > 2

    multiple = math.ceil(len(nums) / 2)

    target = [nums[0], nums[1]] * multiple

    return np.all(nums == target[:len(nums)])


def height_weight_correction(x):
    """
    Correct height and weight via BMI and rules.
    Set invalid values as none

    :param x: line of dataframe
    :param wgt_col: weight column name
    :param hgt_col: height column name
    :param age_col: age column name
    :return: correct line of dataframe
    """

    weight = x[WGT_COL]
    height = x[HGT_COL]
    age = x[AGE_COL]

    assert not pd.isna(age), 'Age cannot be none'

    weight = None if not weight else float(weight)
    height = None if not height else float(height)
    age = float(age)

    weight_corr = deepcopy(weight)
    height_corr = deepcopy(height)
    bmi = None
    if height is not None and weight is not None:
        bmi = weight/np.square(height/100)

        bmi_tmp1 = weight/np.square(height/10)
        bmi_tmp2 = height/np.square(weight/100)
        bmi_tmp3 = weight/np.square((height+100)/100)

        if height < 140:
            if height < weight:     # 身高和体重之差小于0
                if 10 < height < 20 and 12 <= bmi_tmp1 <= 45:
                    height_corr = height * 10
                    bmi = bmi_tmp1
                elif 20 < height < 100 and 12 <= bmi_tmp3 <= 45:
                    height_corr = height + 100
                    bmi = bmi_tmp3
                elif 12 <= bmi_tmp2 <= 45:
                    height_corr, weight_corr = weight, height
                    bmi = bmi_tmp2
                else:
                    height_corr = None
            elif height == weight:      # 身高等于体重
                height_corr = height if age < 14 else None
                weight_corr = None if age < 14 else weight
            elif (bmi > 45 or bmi < 12) and age > 14:   # 身高大于体重时，若BMI不正常则身高置空
                height_corr = None
        elif bmi < 12 or bmi > 45:
            weight_corr = None
    elif height is not None and height < 140 and weight is None and age >= 14:
        height_corr = None

    # 判断体重小于10和大于130的情况
    if weight_corr is not None and weight_corr < 10:
        if age < 10:
            if bmi is not None and (bmi < 12 or bmi > 45):
                weight_corr = None
        else:
            weight_corr = None
    elif weight_corr is not None and weight_corr >= 10 and bmi is not None and (bmi < 12 or bmi > 45):
        weight_corr = None

    x[WGT_COL] = weight_corr
    x[HGT_COL] = height_corr

    return x


def convert_float(x):
    x = x.replace('。', '.')
    x = x.replace('〉', '>')
    x = x.replace('＞', '>')

    try:
        res = float(x)
    except:
        try:
            res = float(x[1:]) if x[0] in ['>', '<'] else .0
        except:
            res = .0

    return res
#!/usr/bin/env python #
# -*- coding: utf-8 -*-
#
# Copyright (c) 2024 fwyy.com, Inc. All Rights Reserved
#
"""
# Power by YunXING 2024/4/22 15:53
# File: setting.py
# Description:
"""
# 系统内置引用

# 第三方库引入

# 业务引入
from parsers import (
    modify_order_parser_pamba,
    modify_order_parser_dicynone,
    modify_order_parser_warfarin,
    modify_order_parser_human_fibrinogen,
    modify_order_parser_vitamin,
    modify_order_parser_heparin_sodium_injection,
    modify_order_parser_enoxaparin_sodium_injection,
    modify_order_parser_fondaparinux_injection,
    modify_order_parser_clexane,
    modify_order_parser_clopidogrel_tablet,
)

TEST_NAME_2_IDA = {
    '*丙氨酸氨基转移酶': '5221',
    '*天门冬氨酸氨基转移酶': '5222',
    '*尿素氮': '5244',
    '*总蛋白': '5037',
    '*白蛋白': '5002',
    '*血红蛋白浓度': '5347',
    '*肌酐': '5231',
    'D-二聚体': '5182',
    '凝血酶原时间': '5142',
    '凝血酶时间': '5259',
    '*血小板总数': '5349',
    '纤维蛋白原测定': '5140',
    '(PT)国际标准比值': '5211',
}

HEMO_DRUG_NAME_AND_IDS = [
    ('维生素k', [24074, 23534, 22734, 212428, 204693]),
    ('止血敏', [10852]),
    ('止血芳酸', [4242, 1512, 23795]),
    ('诺其', [18015]),
    ('苏灵', [16157]),
    ('人纤维蛋白原', [21554]),
    ('人凝血酶原复合物', [21214]),
    ('肝素钠注射液', [2670, 4061]),
    ('依诺肝素钠注射液', [29234]),      # 低分子肝素，化学成分：低分子肝素钠
    ('磺达肝癸钠注射液', [27854, 24614, 13392]),    # 低分子肝素，化学成分：低分子肝素钠  27854, 24614 -> 磺达肝癸钠注射液 13392 -> 磺达肝癸钠注射液（安卓
    ('克赛', [6374]),     # 低分子肝素，化学成分：低分子肝素钠
    ('硫酸氢氯吡格雷片', [10933, 1928]),  # 10933 -> 泰嘉  1928 -> 波立维
]

DRUG_NAME_2_EXTRACT_FUNC = {
    '华法林': lambda df: df[df.drug_name.str.contains('华法林')],
    '胺碘酮': lambda df: df[df.drug_name.str.contains('可达龙')],
    '维生素k': lambda df: df[
        (df.drug_name.str.contains('维生素k')) | (df.drug_id.isin([1445, 13732, 22734, 21814, 24074, 23534]))],
    '止血敏': lambda df: df[(df.drug_name.str.contains('止血敏')) | (df.drug_name.str.contains('酚磺乙胺')) | (
        df.drug_id.isin([5754, 4064, 1615, 10852]))],
    '止血芳酸': lambda df: df[(df.drug_name.str.contains('止血芳酸')) | (df.drug_name.str.contains('氨甲苯酸')) | (
        df.drug_id.isin([4242, 1512, 23795]))],
    '诺其': lambda df: df[(df.drug_name.str.contains('诺其')) | (df.drug_name.str.contains('重组人凝血因子vlla')) | (
        df.drug_id.isin([6012, 18015]))],
    '苏灵': lambda df: df[
        (df.drug_name.str.contains('苏灵')) | (df.drug_name.str.contains('尖吻蝮蛇血凝酶')) | (df.drug_id.isin([16157]))],
    '人纤维蛋白原': lambda df: df[(df.drug_name.str.contains('人纤维蛋白原')) | (df.drug_id.isin([2489, 20414, 18054, 21554]))],
    '人凝血酶原复合物': lambda df: df[(df.drug_name.str.contains('人凝血酶原复合物')) | (
        df.drug_id.isin([7292, 6692, 18235, 12212, 11552, 10932, 13892, 21214]))],
    '肝素钠注射液': lambda df: df[(df.drug_name.str.contains('肝素钠注射液')) & (~df.drug_name.str.contains('依诺'))],
    '依诺肝素钠注射液': lambda df: df[df.drug_name.str.contains('依诺肝素钠注射液')],
    '磺达肝癸钠注射液': lambda df: df[df.drug_name.str.contains('磺达肝癸钠注射液')],
    '克赛': lambda df: df[df.drug_name.str.contains('克赛')],
    '硫酸氢氯吡格雷片': lambda df: df[(df.drug_name.str.contains('泰嘉')) | (df.drug_name.str.contains('波立维'))],
}


DRUG_NAME_2_MODIFY_ORDER_PARSER = {
    '华法林': modify_order_parser_warfarin,
    '维生素k': modify_order_parser_vitamin,
    '止血敏': modify_order_parser_dicynone,
    '止血芳酸': modify_order_parser_pamba,
    '人纤维蛋白原': modify_order_parser_human_fibrinogen,
    '肝素钠注射液': modify_order_parser_heparin_sodium_injection,
    '依诺肝素钠注射液': modify_order_parser_enoxaparin_sodium_injection,
    '磺达肝癸钠注射液': modify_order_parser_fondaparinux_injection,
    '克赛': modify_order_parser_clexane,
    '硫酸氢氯吡格雷片': modify_order_parser_clopidogrel_tablet,
}

SIGN = {
    'default': 'default',
    'cancel': '停药',
    'modify': '调药',
    'long_order': '长嘱',
    'short_order': '临嘱',
    'multi_order': '多条临嘱或长嘱',
    'sum': '药量叠加',
    'fill': '填补',
    'memo_stop': 'memo停',   # memo: 此条医嘱是否被正常执行，调药/停药
}

# 恢复室
WARD_RECOVERY = {'BQ63', 'BQ64', 'BQ66', 'BQ68', 'BQ69'}
# 重症监护室
WARD_SEVERE = {'BQ71', 'BQ72', 'BQ73', 'BQ74', 'BQ75', 'BQB9'}
# 成人心外科一二三五六七病区 + 血管中心一二三病区
WARD_TARGET = {'BQA7', 'BQA9', 'BQB0', 'BQB3', 'BQG9', 'BQF8', 'BQA5', 'BQA6', 'BQA8'}
# 线上生产环境目标病区（与线上服务 conf_prod/wdp_settings.py 保持一致，较WARD_TARGET新增BQN5、BQN6）
# 线上口径模型（online_dos_ts_dataloader）的病区特征编码必须使用该集合
WARD_TARGET_PROD = {'BQA7', 'BQA9', 'BQB0', 'BQB3', 'BQG9', 'BQF8', 'BQA5', 'BQA6', 'BQA8', 'BQN5', 'BQN6'}
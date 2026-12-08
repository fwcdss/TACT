#!/usr/bin/env python #
# -*- coding: utf-8 -*-
#
# Copyright (c) 2024 fwyy.com, Inc. All Rights Reserved
#
"""
# Power by YunXING 2024/4/22 15:53
# File: step1_database_to_rowdata.py
# Description:
"""
# 系统内置引用
import os
import sys

# 第三方库引入
import warnings
import pandas as pd
import numpy as np
from tqdm import tqdm
from pathlib import Path
from collections import defaultdict, namedtuple

# 业务引入
from src.utils.warfarin_data_processor.tools import is_alternate, height_weight_correction, time_conversion_trial, convert_float
from setting import (
    DRUG_NAME_2_EXTRACT_FUNC,
    DRUG_NAME_2_MODIFY_ORDER_PARSER,
    SIGN,
    WARD_RECOVERY,
    WARD_SEVERE,
    WARD_TARGET,
    HEMO_DRUG_NAME_AND_IDS,
    TEST_NAME_2_IDA,
)

warnings.filterwarnings('ignore')


def convert_type(df, col_names, dtype_fn):
    for col in col_names:
        df[col] = df[col].apply(lambda x: x if pd.isna(x) else dtype_fn(x))


def get_basic_info(df):
    df.columns = [col.lower() for col in df.columns]
    print('----BASIC----')

    # hisidb, bah lvef 转int或float
    df.bah = df.bah.apply(lambda x: x if pd.isna(x) else int(x))
    df.hisidb = df.hisidb.apply(lambda x: x if pd.isna(x) else int(x))
    df.lvef = df.lvef.apply(lambda x: x if pd.isna(x) else float(x))

    # 过滤 - 出院诊断为空的数据
    df.dropna(subset=['discharge_diagnosis'], inplace=True)
    # --------------------------更改列名--------------------------
    # 手术类型改名
    df.rename(columns={
        'aortic_valve_surgert_type': 'aortic_valve_surgery_type',
        'bi_valve_surgert_type': 'bi_valve_surgery_type',
        'tri_valve_surgert_type': 'tri_valve_surgery_type'
    }, inplace=True)

    # 基因型信息改名
    df.rename(columns={
        'vkorc1_5739': 'vokorc1',
        'vkorc1_6316': 'cyp4f2',
        'cyp2c9_5740': 'cyp2c9'
    }, inplace=True)

    # --------------------------计算新增列--------------------------
    df['is_atrial_fibril'] = df.discharge_diagnosis.str.contains('房颤').astype(int)

    # 是否换瓣患者
    df['is_valve_replace'] = ((df.aortic_valve_surgery_type == 1)
                              | (df.bi_valve_surgery_type == 1)
                              | (df.tri_valve_surgery_type == 1)).astype(int)

    # 是否包含成形术
    df['is_forming'] = ((df.aortic_valve_surgery_type == 2)
                        | (df.bi_valve_surgery_type == 2)
                        | (df.tri_valve_surgery_type == 2)).astype(int)

    # 基因型映射
    df['cyp2c9'] = df['cyp2c9'].map({'AA': '*1/*1',
                                     'AC': '*1/*3',
                                     'CC': '*3/*3',
                                     '*1/*1': '*1/*1',
                                     '*1/*2': '*1/*2',
                                     '*1/*3': '*1/*3',
                                     '*3/*3': '*3/*3',
                                     }, na_action='ignore')

    # 手术诊断中抽取： 卒中史，肺栓塞史，深静脉血栓
    df['history_stroke'] = (df['surgery_diagnosis'].str.contains('卒中') == True).astype(int)
    df['history_pulmonary_embolism'] = (df['surgery_diagnosis'].str.contains('肺栓塞') == True).astype(int)
    df['history_deep_venous_thrombosis'] = (df['surgery_diagnosis'].str.contains('深静脉血栓') == True).astype(int)

    # 瓣膜类型
    valve_type = []
    for i in df.index:
        implantation_type = df.loc[i, 'implantation_type']
        surgery_name = df.loc[i, 'surgery_name']

        tmp = [0, 0, 0]  # bio, mechanical, ring
        if isinstance(implantation_type, str):  # 根据植入物类型判断
            if '生物瓣' in implantation_type:
                tmp[0] = 1
            if '机械瓣' in implantation_type or '机械二尖瓣' in implantation_type:
                tmp[1] = 1
            if '成形环' in implantation_type:
                tmp[2] = 1

        if isinstance(surgery_name, str):  # 根据手术名称判断
            if tmp[0] == 0 and '生物瓣' in surgery_name:
                tmp[0] = 1
            if tmp[1] == 0 and '机械瓣' in surgery_name:
                tmp[1] = 1

        valve_type.append(tmp)

    df_valve_type = pd.DataFrame(data=np.array(valve_type),
                                 columns=['is_bio_valve', 'is_mecha_valve', 'is_ring'],
                                 index=df.index)

    # 瓣膜大小
    valve_size = []
    for item in df['valve_size']:
        tmp = [0, 0]
        if isinstance(item, str):
            for sub in item.strip().split(' '):
                name, size = sub.strip().split('：')
                if name == '主动脉瓣尺寸':
                    tmp[0] = int(size)
                elif name == '二尖瓣尺寸':
                    tmp[1] = int(size)
        valve_size.append(tmp)

    df_valve_size = pd.DataFrame(data=np.array(valve_size), columns=['aortic_valve_size', 'bi_valve_size'],
                                 index=df.index)

    # concat
    df_concat = pd.concat([df, df_valve_type, df_valve_size], axis=1)

    # set INR
    df_concat['inr_lower'] = 1.8
    df_concat['inr_upper'] = 2.5

    # --------------------------数据筛选--------------------------
    # 只纳入换瓣和成形术的患者
    df_include = df_concat[(df_concat.is_valve_replace == 1) | (df_concat.is_forming == 1)]
    print(f'Include: {df_include.hisidb.nunique(), len(df_include)}\n')

    # 过滤 - 多条换瓣手术信息的患者
    df_final = df_include.drop_duplicates('hisidb', keep=False, inplace=False)
    print(f'Filter multi basic info: {df_include.hisidb.nunique(), len(df_include)}\n')

    df_final.reset_index(drop=True, inplace=True)
    print(f'Final: {df_final.hisidb.nunique(), len(df_final)}\n')

    # --------------------------数据填补--------------------------
    # 修正身高体重
    df_final = df_final.apply(height_weight_correction, axis=1)

    # 身高/体重, 用男/女平均值填充空值
    man_avg_height = round(df_final[df_final.gender == '男'].height.mean(), 1)
    woman_avg_height = round(df_final[df_final.gender == '女'].height.mean(), 1)
    print(f'man height avg: {man_avg_height}')
    print(f'woman height avg: {woman_avg_height}')
    man_avg_weight = round(df_final[df_final.gender == '男'].weight.mean(), 1)
    woman_avg_weight = round(df_final[df_final.gender == '女'].weight.mean(), 1)
    print(f'man weight avg: {man_avg_weight}')
    print(f'woman weight avg: {woman_avg_weight}')
    df_final[df_final.gender == '男'] = df_final[df_final.gender == '男'].fillna(
        {'height': man_avg_height, 'weight': man_avg_weight})
    df_final[df_final.gender == '女'] = df_final[df_final.gender == '女'].fillna(
        {'height': woman_avg_height, 'weight': woman_avg_weight})

    # 打印空置率
    print('\n空值率:')
    for col in df_final.columns:
        ratio_nan_float = df_final[col].isna().sum() / len(df_final)
        if ratio_nan_float > 0:
            print(f'{col}: {round(ratio_nan_float*100, 1)}')

    df_final.fillna(0, inplace=True)

    return df_final

'''
def get_drug_info_old(df_drug, df_basic, df_test):
    df_drug.columns = [col.lower() for col in df_drug.columns]
    print('----DRUG----')
    print(f'Original: {df_drug.hisidb.nunique(), len(df_drug)}\n')

    # ------------------- 取三张表的hisidb交集 -------------------
    hisidb_intersection = set(df_basic.hisidb.unique().tolist()) & set(df_drug.hisidb.unique().tolist()) & set(
        df_test.hisidb.unique().tolist())

    df_basic = df_basic[df_basic.hisidb.isin(hisidb_intersection)]
    df_drug = df_drug[df_drug.hisidb.isin(hisidb_intersection)]
    df_test = df_test[df_test.hisidb.isin(hisidb_intersection)]
    print(f'hisidb intersection: {df_drug.hisidb.nunique(), len(df_drug)}\n')

    # drug数值类型转换
    df_drug.hisidb = df_drug.hisidb.apply(lambda x: x if pd.isna(x) else int(x))
    df_drug.bah = df_drug.bah.apply(lambda x: x if pd.isna(x) else int(x))
    df_drug.drug_id = df_drug.drug_id.apply(lambda x: x if pd.isna(x) else int(x))
    df_drug.drug_dosage = df_drug.drug_dosage.apply(lambda x: x if pd.isna(x) else float(x))

    # 时间列类型转换
    df_drug['execute_time'] = pd.to_datetime(df_drug['execute_time'])  # str -> datetime
    df_drug['order_time'] = pd.to_datetime(df_drug['order_time'])  # str -> datetime

    # 生成执行时间、医嘱时间的日期的列
    df_drug['execute_time_date'] = pd.to_datetime(df_drug.execute_time.apply(lambda x: x.date()))  # 仅保留日期
    df_drug['order_time_date'] = pd.to_datetime(df_drug.order_time.apply(lambda x: x.date()))  # 仅保留日期

    # 过滤 - drug_id为1的数据
    df_drug = df_drug[~(df_drug.drug_id == 1)]
    print(f'Filter drug_id = 1: {df_drug.hisidb.nunique(), len(df_drug)}\n')

    # 填充 - memo为空的填补“执行”
    df_drug.memo = df_drug.memo.fillna('执行')

    # 过滤 - 国产用药的患者
    hisidb_to_delete = df_drug[df_drug.drug_id == 2412].hisidb.unique()
    df_drug = df_drug[~df_drug.hisidb.isin(hisidb_to_delete)]
    print(f'Filter homegrown warfarin patients: {df_drug.hisidb.nunique(), len(df_drug)}\n')

    # 过滤 - 去过重症监护室/急诊的患者
    hisidb_to_delete = df_drug[df_drug.bqdm.isin(WARD_SEVERE)].hisidb.unique()
    df_drug = df_drug[~df_drug.hisidb.isin(hisidb_to_delete)]
    print(f'Filter ICU patients: {df_drug.hisidb.nunique(), len(df_drug)}\n')

    # 过滤 - 非成人外科的用药数据
    df_drug = df_drug[df_drug.bqdm.isin(WARD_TARGET)]
    print(f'Filter none target data: {df_drug.hisidb.nunique(), len(df_drug)}\n')

    # ====================== 生成每个药品的时间序列 ======================
    drug_name_2_ts_data = {}
    for name, func in DRUG_NAME_2_EXTRACT_FUNC.items():
        print(name)
        # 获取可修改医嘱parser
        modify_order_parser = DRUG_NAME_2_MODIFY_ORDER_PARSER.get(name, None)
        # 匹配对应药品的数据
        df_single_drug = func(df_drug)
        # memo包含‘停’的数据 = 停药医嘱
        df_memo_stop = df_single_drug[(~df_single_drug.memo.isna()) & (df_single_drug.memo.str.contains('停'))]
        df_other = df_single_drug[~df_single_drug.index.isin(df_memo_stop.index)]
        # 执行用药
        df_execute = df_other[df_other.yzlb == '药品']
        # 可修改医嘱
        df_order = df_other[~(df_other.yzlb == '药品')]

        # --------------- 长嘱、临嘱、可修改医嘱整合 ---------------
        hisidb_sum_host = set()

        # 新增一列sign, 表示此条数据属于哪类别：临嘱，长嘱，可修改医嘱，填补，memo停
        df_execute['sign'] = SIGN['default']

        RowOrder = namedtuple('Row', ['execute_type', 'drug_dosage', 'drug_unit', 'ward'])
        df_drug_host = []
        for hisidb, df_sub_drug in df_execute.groupby('hisidb', as_index=False):
            # ---------- 获取可修改医嘱的信息 ----------
            df_sub_order = df_order[df_order.hisidb == hisidb].sort_values('order_time')
            # 解析可修改医嘱
            order_time_2_op = defaultdict(list)
            if modify_order_parser:  # 有可修改医嘱
                for i in df_sub_order.index:
                    order_date = df_sub_order.loc[i, 'order_time_date']
                    order_text = df_sub_order.loc[i, 'drug_name'].strip().lower()
                    drug_unit = df_sub_order.loc[i, 'drug_unit']
                    ward = df_sub_order.loc[i, 'bqdm']

                    execute_type, drug_dosage = modify_order_parser(order_text)
                    if execute_type is None:
                        print(order_text)
                        continue

                    time_res = time_conversion(order_text, order_date)

                    if isinstance(time_res, list):
                        for ts in time_res:
                            order_time_2_op[ts].append(RowOrder(execute_type, drug_dosage, drug_unit, ward))
                    else:
                        order_time_2_op[time_res].append(RowOrder(execute_type, drug_dosage, drug_unit, ward))

            # ---------- 用药数据填补 ----------
            df_sub_drug = df_sub_drug.sort_values(by=['execute_time_date'])

            # 存在同一天多次用药的数据，聚合
            columns_2_agg = {col: 'first' for col in df_sub_drug.columns if col != 'execute_time_date'}
            columns_2_agg['drug_dosage'] = lambda x: x.tolist()
            columns_2_agg['yzlx'] = lambda x: x.tolist()

            df_sub_group = df_sub_drug.groupby('execute_time_date').agg(columns_2_agg)

            if name == '华法林':  # 仅华法林填补时间
                # interpolation
                df_sub = df_sub_group.asfreq('D')
                df_sub.reset_index(drop=False, inplace=True)

                # ffill方式填充的列
                columns_fillna = [col for col in df_sub.columns if col not in ['drug_dosage', 'sign']]

                # ffill空值填充
                df_sub[columns_fillna] = df_sub[columns_fillna].fillna(method='ffill')  # ffill for other columns
                df_sub.drug_dosage = df_sub.drug_dosage.fillna(0)  # 0 for drug_dosage
                df_sub.sign = df_sub.sign.fillna(SIGN['fill'])

                # memo停药 代替空值填充的sign
                df_memo_stop_sub = df_memo_stop[df_memo_stop.hisidb == hisidb]
                df_sub.loc[(df_sub.sign == SIGN['fill']) & (
                    df_sub.execute_time_date.isin(df_memo_stop_sub.execute_time_date)), 'sign'] = SIGN['memo_stop']
            else:
                df_sub = df_sub_group.reset_index(drop=False, inplace=False)

            # ---------- 按天整理用药数据 ----------
            drug_data = []
            for dt, df_sub_sub in df_sub.groupby('execute_time_date', as_index=False):
                if modify_order_parser and dt in order_time_2_op:  # 有可修改医嘱
                    orders = order_time_2_op[dt]
                    if len(orders) == 1:  # 只有一条可修改医嘱
                        row_order = orders[0]
                        if row_order.execute_type in [0, 1]:  # 停药 or 调药
                            drug_data.append([hisidb,
                                              dt,
                                              dt,  # 停药/调药没有执行时间，用dt占位
                                              row_order.drug_dosage,
                                              row_order.drug_unit,
                                              row_order.ward,
                                              SIGN['cancel'] if row_order.execute_type == 0 else SIGN['modify']])
                        else:
                            raise Exception(f'Unexpected execution type: {row_order.execute_type} of {hisidb}')
                    else:  # 多条可修改医嘱
                        for row_order in orders:
                            if row_order.execute_type == 0:  # 停药优先级高于调药，多个调药取最后一个，有一条停药就跳出循环
                                drug_data.append([hisidb,
                                                  dt,
                                                  dt,  # 停药没有执行时间，用dt占位
                                                  row_order.drug_dosage,
                                                  row_order.drug_unit,
                                                  row_order.ward,
                                                  SIGN['cancel']])
                                break
                        else:
                            drug_data.append([hisidb,
                                              dt,
                                              dt,  # 调药没有执行时间，用dt占位
                                              row_order.drug_dosage,
                                              row_order.drug_unit,
                                              row_order.ward,
                                              SIGN['modify']])
                else:  # 没有可修改医嘱
                    row_data = df_sub_sub.iloc[0, :]

                    if row_data.drug_dosage == 0:  # 填充数据
                        drug_data.append([hisidb,
                                          dt,
                                          dt,  # 没有执行时间，用dt占位
                                          row_data.drug_dosage,
                                          row_data.drug_unit,
                                          row_data.bqdm,
                                          row_data.sign])
                    elif len(row_data.drug_dosage) == 1:  # 只有一条执行用药
                        order_type = row_data.yzlx[0]
                        if order_type == '长嘱':
                            sign = SIGN['long_order']
                        elif order_type == '临嘱':
                            sign = SIGN['short_order']
                        else:
                            raise Exception(f'Unvalid order type {order_type}')

                        drug_data.append([hisidb,
                                          dt,
                                          row_data.execute_time,
                                          row_data.drug_dosage[0],
                                          row_data.drug_unit,
                                          row_data.bqdm,
                                          sign])
                    else:  # 多条执行用药
                        order_types = row_data.yzlx
                        # 一条临嘱，一条长嘱，药量相加
                        if len(order_types) == 2 and '临嘱' in order_types and '长嘱' in order_types:
                            _drug_dosage = sum(row_data.drug_dosage)
                            _drug_unit = row_data.drug_unit
                            _execute_time = row_data.execute_time
                            _ward = row_data.bqdm  # 病区取第一个，理论上一样
                            drug_data.append([hisidb,
                                              dt,
                                              _execute_time,
                                              _drug_dosage,
                                              _drug_unit,
                                              _ward,
                                              SIGN['sum']])
                            hisidb_sum_host.add(hisidb)
                        else:  # 多条临嘱或多条长嘱，删除
                            _drug_dosage = sum(row_data.drug_dosage)
                            _drug_unit = row_data.drug_unit
                            _execute_time = row_data.execute_time
                            _ward = row_data.bqdm  # 病区取第一个，理论上一样
                            drug_data.append([hisidb,
                                              dt,
                                              _execute_time,
                                              _drug_dosage,
                                              _drug_unit,
                                              _ward,
                                              SIGN['sum']])
                            hisidb_sum_host.add(hisidb)
                            # drug_data.append([hisidb, None, None, None, None, None, None])

            assert len(drug_data) == df_sub.execute_time_date.nunique()

            df_drug_data = pd.DataFrame(data=drug_data,
                                        columns=['hisidb', 'execute_time_date', 'execute_time', 'drug_dosage',
                                                 'drug_unit', 'ward', 'sign'])

            df_drug_host.append(df_drug_data)

        if len(df_drug_host) == 0:
            drug_name_2_ts_data[name] = []
            continue

        df_single_drug = pd.concat(df_drug_host)
        df_single_drug.reset_index(drop=True, inplace=True)

        # 过滤 - 同一天包含多条长嘱或多条临嘱的患者
        hisidb_to_delete = df_single_drug[df_single_drug.ward.isna()].hisidb.unique()
        df_single_drug = df_single_drug[~df_single_drug.hisidb.isin(hisidb_to_delete)]
        print(
            f'Filter patients with multi orders on the same day: {df_single_drug.hisidb.nunique(), len(df_single_drug), len(hisidb_sum_host)}\n')

        drug_name_2_ts_data[name] = df_single_drug

    # ====================== 华法林 ======================
    df_warfarin = drug_name_2_ts_data['华法林']
    print(f'Warfarin: {df_warfarin.hisidb.nunique(), len(df_warfarin)}')

    # 转换 - 小于0.5 and 不等于0的药量归为0.5mg
    df_warfarin.drug_dosage = df_warfarin.drug_dosage.apply(lambda x: x if (x == 0) or (x >= 0.5) else 0.5)

    # 过滤 - 恢复室前后都用过华法林的
    hisidb_to_delete = []
    for hisidb, df_sub in df_warfarin.groupby('hisidb', as_index=False):
        wards = df_sub.sort_values('execute_time_date').ward.values

        num_inter = len([w for w in wards if w in WARD_RECOVERY])

        if num_inter > 0 and wards[0] not in WARD_RECOVERY and wards[-1] not in WARD_RECOVERY:
            hisidb_to_delete.append(hisidb)
    df_warfarin = df_warfarin[~df_warfarin.hisidb.isin(hisidb_to_delete)]
    print(f'Filter recovery room patients who use warfarain before surgery: {df_warfarin.hisidb.nunique(), len(df_warfarin)}')

    # 过滤 - 恢复室的数据
    df_warfarin = df_warfarin[~df_warfarin.ward.isin(WARD_RECOVERY)]
    print(f'Filter recovery room data: {df_warfarin.hisidb.nunique(), len(df_warfarin)}')

    # 过滤 - 药量为0的比例>0.5
    df_tmp = df_warfarin.copy(deep=True)
    df_tmp['ratio'] = df_tmp.groupby('hisidb')['drug_dosage'].transform(lambda x: (x == 0).sum() / len(x))
    df_tmp.drop_duplicates('hisidb', inplace=True)

    hisidb_to_delete = df_tmp.loc[df_tmp.ratio > 0.5, 'hisidb'].values
    df_warfarin = df_warfarin[~df_warfarin.hisidb.isin(hisidb_to_delete)]
    print(f'Filter 0 ratio > 0.5: {df_warfarin.hisidb.nunique(), len(df_warfarin)}')

    # 删除用药次数小于3或大于30的患者数据(药量不为0的数据)
    df_tmp = df_warfarin[df_warfarin.drug_dosage != 0]
    hisidb_to_delete = [hisidb for hisidb, sign in ((df_tmp.hisidb.value_counts() < 3) | (df_tmp.hisidb.value_counts() > 30)).items() if sign]
    df_warfarin = df_warfarin[~df_warfarin.hisidb.isin(hisidb_to_delete)]
    print(f'Filter patients times <3 or >30: {df_warfarin.hisidb.nunique(), len(df_warfarin)}')

    # 过滤 - 不符合药量规则患者数据（不能被0.5或0.75整除）
    hisidb_to_delete = df_warfarin[((df_warfarin.drug_dosage > 0.5)
                                    & (df_warfarin.drug_dosage % 0.5 != 0)
                                    & (df_warfarin.drug_dosage % 0.75 != 0))].hisidb.unique()
    df_warfarin = df_warfarin[~df_warfarin.hisidb.isin(hisidb_to_delete)]
    print(f'Filter patients with unnormal dosage: {df_warfarin.hisidb.nunique(), len(df_warfarin)}')

    # 过滤 - 不符合药量规则患者数据（药量不能大于9mg）
    hisidb_to_delete = df_warfarin[df_warfarin.drug_dosage > 9].hisidb.unique()
    df_warfarin = df_warfarin[~df_warfarin.hisidb.isin(hisidb_to_delete)]
    print(f'Filter patients with dosage more than 9mg: {df_warfarin.hisidb.nunique(), len(df_warfarin)}\n')

    # --------------------------胺碘酮--------------------------
    df_amiodarone = drug_name_2_ts_data['胺碘酮']
    print(f'Amiodarone: {df_amiodarone.hisidb.nunique(), len(df_amiodarone)}\n')

    # 转换 - 按单位同一药量
    if len(df_amiodarone) > 0:
        df_amiodarone['drug_dosage'] = df_amiodarone.apply(lambda x: x['drug_dosage'] * 1000 if x['drug_unit'] == 'g' else x['drug_dosage'], axis=1)

    # ------------------ 胺碘酮最近一次用药 -----------------
    df_warfarin_keep = df_warfarin[~df_warfarin.hisidb.isin(df_amiodarone.hisidb.unique())]
    df_warfarin_use = df_warfarin[df_warfarin.hisidb.isin(df_amiodarone.hisidb.unique())]

    amiodarone = []
    for i in tqdm(df_warfarin_use.index):
        hisidb = df_warfarin_use.loc[i, 'hisidb']
        dt_ref = df_warfarin_use.loc[i, 'execute_time_date']

        df_tmp = df_amiodarone[
            (df_amiodarone.hisidb == hisidb) & (df_amiodarone.execute_time_date <= dt_ref)].sort_values(
            by=['execute_time_date'])
        if len(df_tmp) > 0:
            drug_dosage = df_tmp.iloc[-1, :].drug_dosage
            amiodarone.append(drug_dosage)
        else:
            amiodarone.append(.0)

    df_warfarin_keep.loc[:, 'amiodarone_dosage'] = [0] * len(df_warfarin_keep)
    df_warfarin_use.loc[:, 'amiodarone_dosage'] = amiodarone

    df_warfarin = pd.concat([df_warfarin_keep, df_warfarin_use])
    df_warfarin.reset_index(drop=True, inplace=True)

    # ------------------ 止血药 ------------------
    hemo_drug_names_and_new_col_name = [(item[0], str(item[1][0])) for item in HEMO_DRUG_NAME_AND_IDS]

    for name, col in hemo_drug_names_and_new_col_name:
        df_hemo = drug_name_2_ts_data[name]

        if len(df_hemo) == 0:
            df_warfarin[col] = 0
            continue

        df_warfarin_keep = df_warfarin[~df_warfarin.hisidb.isin(df_hemo.hisidb.unique())]
        df_warfarin_use = df_warfarin[df_warfarin.hisidb.isin(df_hemo.hisidb.unique())]

        hemo_drugs_use = []
        for i in tqdm(df_warfarin_use.index):
            hisidb = df_warfarin_use.loc[i, 'hisidb']
            dt_ref = df_warfarin_use.loc[i, 'execute_time_date']

            df_tmp = df_hemo[(df_hemo.hisidb == hisidb) & (df_hemo.execute_time_date == dt_ref)]
            if len(df_tmp) == 1 and '停' not in df_tmp.iloc[0, :].sign:
                hemo_drugs_use.append(1)
            elif len(df_tmp) > 1:
                print(hisidb)
            else:
                hemo_drugs_use.append(0)

        assert len(hemo_drugs_use) == len(df_warfarin_use)

        df_warfarin_use[col] = hemo_drugs_use
        df_warfarin_keep[col] = [0] * len(df_warfarin_keep)

        df_warfarin = pd.concat([df_warfarin_use, df_warfarin_keep])
        df_warfarin.reset_index(drop=True, inplace=True)

    print('------------\n')

    return df_basic, df_warfarin, df_test
'''

def get_drug_info(df_drug, df_basic, df_test):
    df_drug.columns = [col.lower() for col in df_drug.columns]
    print('----DRUG----')
    print(f'Original: {df_drug.hisidb.nunique(), len(df_drug)}\n')

    # ------------------- 取三张表的hisidb交集 -------------------
    hisidb_intersection = set(df_basic.hisidb.unique().tolist()) & set(df_drug.hisidb.unique().tolist()) & set(
        df_test.hisidb.unique().tolist())

    df_basic = df_basic[df_basic.hisidb.isin(hisidb_intersection)]
    df_drug = df_drug[df_drug.hisidb.isin(hisidb_intersection)]
    df_test = df_test[df_test.hisidb.isin(hisidb_intersection)]
    print(f'hisidb intersection: {df_drug.hisidb.nunique(), len(df_drug)}\n')

    # drug数值类型转换
    df_drug.hisidb = df_drug.hisidb.apply(lambda x: x if pd.isna(x) else int(x))
    df_drug.bah = df_drug.bah.apply(lambda x: x if pd.isna(x) else int(x))
    df_drug.drug_id = df_drug.drug_id.apply(lambda x: x if pd.isna(x) else int(x))
    df_drug.drug_dosage = df_drug.drug_dosage.apply(lambda x: x if pd.isna(x) else float(x))

    # 时间列类型转换
    df_drug['execute_time'] = pd.to_datetime(df_drug['execute_time'])  # str -> datetime
    df_drug['order_time'] = pd.to_datetime(df_drug['order_time'])  # str -> datetime

    # 生成执行时间、医嘱时间的日期的列
    df_drug['execute_time_date'] = pd.to_datetime(df_drug.execute_time.apply(lambda x: x.date()))  # 仅保留日期
    df_drug['order_time_date'] = pd.to_datetime(df_drug.order_time.apply(lambda x: x.date()))  # 仅保留日期

    # 过滤 - drug_id为1的数据
    df_drug = df_drug[~(df_drug.drug_id == 1)]
    print(f'Filter drug_id = 1: {df_drug.hisidb.nunique(), len(df_drug)}\n')

    # 填充 - memo为空的填补“执行”
    df_drug.memo = df_drug.memo.fillna('执行')

    # 过滤 - 国产用药的患者
    hisidb_to_delete = df_drug[df_drug.drug_id == 2412].hisidb.unique()
    df_drug = df_drug[~df_drug.hisidb.isin(hisidb_to_delete)]
    print(f'Filter homegrown warfarin patients: {df_drug.hisidb.nunique(), len(df_drug)}\n')

    # 过滤 - 去过重症监护室/急诊的患者
    hisidb_to_delete = df_drug[df_drug.bqdm.isin(WARD_SEVERE)].hisidb.unique()
    df_drug = df_drug[~df_drug.hisidb.isin(hisidb_to_delete)]
    print(f'Filter ICU patients: {df_drug.hisidb.nunique(), len(df_drug)}\n')

    # 过滤 - 在目标科室没有华法林用药记录的患者
    hisidb_to_keep = df_drug[(df_drug.drug_id == 2258) & (df_drug.bqdm.isin(WARD_TARGET))].hisidb.unique()
    df_drug = df_drug[df_drug.hisidb.isin(hisidb_to_keep)]
    print(f'Filter none target data: {df_drug.hisidb.nunique(), len(df_drug)}\n')

    # ====================== 生成每个药品的时间序列 ======================
    drug_name_2_ts_data = {}
    for name, func in DRUG_NAME_2_EXTRACT_FUNC.items():
        print(name)
        # 获取可修改医嘱parser
        modify_order_parser = DRUG_NAME_2_MODIFY_ORDER_PARSER.get(name, None)
        # 匹配对应药品的数据
        df_single_drug = func(df_drug)
        # memo包含‘停’的数据 = 停药医嘱
        df_memo_stop = df_single_drug[(~df_single_drug.memo.isna()) & (df_single_drug.memo.str.contains('停'))]
        df_other = df_single_drug[~df_single_drug.index.isin(df_memo_stop.index)]
        # 执行用药
        df_execute = df_other[df_other.yzlb == '药品']
        # 可修改医嘱
        df_order = df_other[~(df_other.yzlb == '药品')]

        # --------------- 长嘱、临嘱、可修改医嘱整合 ---------------
        hisidb_sum_host = set()

        # 新增一列sign, 表示此条数据属于哪类别：临嘱，长嘱，可修改医嘱，填补，memo停
        df_execute['sign'] = SIGN['default']

        RowOrder = namedtuple('Row', ['execute_type', 'drug_dosage', 'drug_unit', 'ward'])
        df_drug_host = []
        for hisidb, df_sub_drug in df_execute.groupby('hisidb', as_index=False):
            # ---------- 获取可修改医嘱的信息 ----------
            df_sub_order = df_order[df_order.hisidb == hisidb].sort_values('order_time')
            # 解析可修改医嘱
            order_time_2_op = defaultdict(list)
            if modify_order_parser:  # 有可修改医嘱
                for i in df_sub_order.index:
                    order_date = df_sub_order.loc[i, 'order_time_date']
                    order_text = df_sub_order.loc[i, 'drug_name'].strip().lower()
                    drug_unit = df_sub_order.loc[i, 'drug_unit']
                    ward = df_sub_order.loc[i, 'bqdm']

                    execute_type, drug_dosage = modify_order_parser(order_text)
                    if execute_type is None:
                        print(order_text)
                        continue

                    time_res = time_conversion_trial(order_text)

                    if isinstance(time_res, list):
                        for ts in time_res:
                            order_time_2_op[ts].append(RowOrder(execute_type, drug_dosage, drug_unit, ward))
                    else:
                        order_time_2_op[time_res].append(RowOrder(execute_type, drug_dosage, drug_unit, ward))

            # ---------- 用药数据填补 ----------
            df_sub_drug = df_sub_drug.sort_values(by=['execute_time_date'])

            # 存在同一天多次用药的数据，聚合
            columns_2_agg = {col: 'first' for col in df_sub_drug.columns if col != 'execute_time_date'}
            columns_2_agg['drug_dosage'] = lambda x: x.tolist()
            columns_2_agg['yzlx'] = lambda x: x.tolist()

            df_sub_group = df_sub_drug.groupby('execute_time_date').agg(columns_2_agg)

            if name == '华法林':  # 仅华法林填补时间
                # interpolation
                df_sub = df_sub_group.asfreq('D')
                df_sub.reset_index(drop=False, inplace=True)

                # ffill方式填充的列
                columns_fillna = [col for col in df_sub.columns if col not in ['drug_dosage', 'sign']]

                # ffill空值填充
                df_sub[columns_fillna] = df_sub[columns_fillna].fillna(method='ffill')  # ffill for other columns
                df_sub.drug_dosage = df_sub.drug_dosage.fillna(0)  # 0 for drug_dosage
                df_sub.sign = df_sub.sign.fillna(SIGN['fill'])

                # memo停药 代替空值填充的sign
                df_memo_stop_sub = df_memo_stop[df_memo_stop.hisidb == hisidb]
                df_sub.loc[(df_sub.sign == SIGN['fill']) & (
                    df_sub.execute_time_date.isin(df_memo_stop_sub.execute_time_date)), 'sign'] = SIGN['memo_stop']
            else:
                df_sub = df_sub_group.reset_index(drop=False, inplace=False)

            # ---------- 按天整理用药数据 ----------
            drug_data = []
            for dt, df_sub_sub in df_sub.groupby('execute_time_date', as_index=False):
                if modify_order_parser and dt in order_time_2_op:  # 有可修改医嘱
                    orders = order_time_2_op[dt]
                    if len(orders) == 1:  # 只有一条可修改医嘱
                        row_order = orders[0]
                        if row_order.execute_type in [0, 1]:  # 停药 or 调药
                            drug_data.append([hisidb,
                                              dt,
                                              dt,  # 停药/调药没有执行时间，用dt占位
                                              row_order.drug_dosage,
                                              row_order.drug_unit,
                                              row_order.ward,
                                              SIGN['cancel'] if row_order.execute_type == 0 else SIGN['modify']])
                        else:
                            raise Exception(f'Unexpected execution type: {row_order.execute_type} of {hisidb}')
                    else:  # 多条可修改医嘱
                        for row_order in orders:
                            if row_order.execute_type == 0:  # 停药优先级高于调药，多个调药取最后一个，有一条停药就跳出循环
                                drug_data.append([hisidb,
                                                  dt,
                                                  dt,  # 停药没有执行时间，用dt占位
                                                  row_order.drug_dosage,
                                                  row_order.drug_unit,
                                                  row_order.ward,
                                                  SIGN['cancel']])
                                break
                        else:
                            drug_data.append([hisidb,
                                              dt,
                                              dt,  # 调药没有执行时间，用dt占位
                                              row_order.drug_dosage,
                                              row_order.drug_unit,
                                              row_order.ward,
                                              SIGN['modify']])
                else:  # 没有可修改医嘱
                    row_data = df_sub_sub.iloc[0, :]

                    if row_data.drug_dosage == 0:  # 填充数据
                        drug_data.append([hisidb,
                                          dt,
                                          dt,  # 没有执行时间，用dt占位
                                          row_data.drug_dosage,
                                          row_data.drug_unit,
                                          row_data.bqdm,
                                          row_data.sign])
                    elif len(row_data.drug_dosage) == 1:  # 只有一条执行用药
                        order_type = row_data.yzlx[0]
                        if order_type == '长嘱':
                            sign = SIGN['long_order']
                            drug_data.append([hisidb, None, None, None, None, None, None])
                        elif order_type == '临嘱':
                            sign = SIGN['short_order']
                            drug_data.append([hisidb,
                                              dt,
                                              row_data.execute_time,
                                              row_data.drug_dosage[0],
                                              row_data.drug_unit,
                                              row_data.bqdm,
                                              sign])
                        else:
                            raise Exception(f'Unvalid order type {order_type}')


                    else:  # 多条执行用药
                        # order_types = row_data.yzlx
                        # # 一条临嘱，一条长嘱，药量相加
                        # if len(order_types) == 2 and '临嘱' in order_types and '长嘱' in order_types:
                        #     _drug_dosage = sum(row_data.drug_dosage)
                        #     _drug_unit = row_data.drug_unit
                        #     _execute_time = row_data.execute_time
                        #     _ward = row_data.bqdm  # 病区取第一个，理论上一样
                        #     drug_data.append([hisidb,
                        #                       dt,
                        #                       _execute_time,
                        #                       _drug_dosage,
                        #                       _drug_unit,
                        #                       _ward,
                        #                       SIGN['sum']])
                        #     hisidb_sum_host.add(hisidb)
                        # else:  # 多条临嘱或多条长嘱，删除
                        #     _drug_dosage = sum(row_data.drug_dosage)
                        #     _drug_unit = row_data.drug_unit
                        #     _execute_time = row_data.execute_time
                        #     _ward = row_data.bqdm  # 病区取第一个，理论上一样
                        #     drug_data.append([hisidb,
                        #                       dt,
                        #                       _execute_time,
                        #                       _drug_dosage,
                        #                       _drug_unit,
                        #                       _ward,
                        #                       SIGN['sum']])
                        #     hisidb_sum_host.add(hisidb)
                        drug_data.append([hisidb, None, None, None, None, None, None])

            assert len(drug_data) == df_sub.execute_time_date.nunique()

            df_drug_data = pd.DataFrame(data=drug_data,
                                        columns=['hisidb', 'execute_time_date', 'execute_time', 'drug_dosage',
                                                 'drug_unit', 'ward', 'sign'])

            df_drug_host.append(df_drug_data)

        if len(df_drug_host) == 0:
            drug_name_2_ts_data[name] = []
            continue

        df_single_drug = pd.concat(df_drug_host)
        df_single_drug.reset_index(drop=True, inplace=True)

        # 过滤 - 同一天包含多条长嘱或多条临嘱的患者
        hisidb_to_delete = df_single_drug[df_single_drug.ward.isna()].hisidb.unique()
        df_single_drug = df_single_drug[~df_single_drug.hisidb.isin(hisidb_to_delete)]
        print(
            f'Filter patients with multi orders on the same day: {df_single_drug.hisidb.nunique(), len(df_single_drug), len(hisidb_sum_host)}\n')

        drug_name_2_ts_data[name] = df_single_drug

    # ====================== 华法林 ======================
    df_warfarin = drug_name_2_ts_data['华法林']
    print(f'Warfarin: {df_warfarin.hisidb.nunique(), len(df_warfarin)}')

    # 转换 - 小于0.5 and 不等于0的药量归为0.5mg
    df_warfarin.drug_dosage = df_warfarin.drug_dosage.apply(lambda x: x if (x == 0) or (x >= 0.5) else 0.5)

    # 过滤 - 不满足从恢复室到病房住院顺序的患者（包括只在恢复室的患者）
    hisidb_to_delete = []
    for hisidb, df_sub in df_warfarin.groupby('hisidb', as_index=False):
        wards = df_sub.sort_values('execute_time_date').ward.values

        # 只在恢复室用药，没进过病房的
        if len(set(wards)) == 1 and wards[0] not in WARD_TARGET:
            hisidb_to_delete.append(hisidb)
            continue

        sign = False
        for ward in wards:
            if not sign and ward in WARD_TARGET:
                sign = True

            if sign and ward not in WARD_TARGET:
                hisidb_to_delete.append(hisidb)
                break

    df_warfarin = df_warfarin[~df_warfarin.hisidb.isin(hisidb_to_delete)]
    print(f'Filter patients not follow recovery room -> ward order and only recovery: {df_warfarin.hisidb.nunique(), len(df_warfarin)}')

    # # 过滤 - 恢复室的数据
    # df_warfarin = df_warfarin[~df_warfarin.ward.isin(WARD_RECOVERY)]
    # print(f'Filter recovery room data: {df_warfarin.hisidb.nunique(), len(df_warfarin)}')

    # 删除用药次数小于3或大于15的患者数据
    # df_tmp = df_warfarin[df_warfarin.drug_dosage != 0]
    hisidb_to_delete = [hisidb for hisidb, sign in
                        ((df_warfarin.hisidb.value_counts() < 3) | (df_warfarin.hisidb.value_counts() > 15)).items() if
                        sign]
    df_warfarin = df_warfarin[~df_warfarin.hisidb.isin(hisidb_to_delete)]
    print(f'Filter patients times <3 or >15: {df_warfarin.hisidb.nunique(), len(df_warfarin)}')

    # 过滤 - 药量为0的比例>0.5
    df_tmp = df_warfarin.copy(deep=True)
    df_tmp['ratio'] = df_tmp.groupby('hisidb')['drug_dosage'].transform(lambda x: (x == 0).sum() / len(x))
    df_tmp.drop_duplicates('hisidb', inplace=True)

    hisidb_to_delete = df_tmp.loc[df_tmp.ratio > 0.5, 'hisidb'].values
    df_warfarin = df_warfarin[~df_warfarin.hisidb.isin(hisidb_to_delete)]
    print(f'Filter 0 ratio > 0.5: {df_warfarin.hisidb.nunique(), len(df_warfarin)}')

    # 过滤 - 不符合药量规则患者数据（不能被0.75整除）
    hisidb_to_delete = df_warfarin[((df_warfarin.drug_dosage > 0) & (df_warfarin.drug_dosage % 0.75 != 0))].hisidb.unique()
    df_warfarin = df_warfarin[~df_warfarin.hisidb.isin(hisidb_to_delete)]
    print(f'Filter patients with unnormal dosage: {df_warfarin.hisidb.nunique(), len(df_warfarin)}')

    # 过滤 - 不符合药量规则患者数据（药量不能大于9mg）
    hisidb_to_delete = df_warfarin[df_warfarin.drug_dosage > 9].hisidb.unique()
    df_warfarin = df_warfarin[~df_warfarin.hisidb.isin(hisidb_to_delete)]
    print(f'Filter patients with dosage more than 9mg: {df_warfarin.hisidb.nunique(), len(df_warfarin)}\n')

    # --------------------------胺碘酮--------------------------
    df_amiodarone = drug_name_2_ts_data['胺碘酮']
    print(f'Amiodarone: {df_amiodarone.hisidb.nunique(), len(df_amiodarone)}\n')

    # 转换 - 按单位同一药量
    if len(df_amiodarone) > 0:
        df_amiodarone['drug_dosage'] = df_amiodarone.apply(lambda x: x['drug_dosage'] * 1000 if x['drug_unit'] == 'g' else x['drug_dosage'], axis=1)

    # ------------------ 胺碘酮最近一次用药 -----------------
    df_warfarin_keep = df_warfarin[~df_warfarin.hisidb.isin(df_amiodarone.hisidb.unique())]
    df_warfarin_use = df_warfarin[df_warfarin.hisidb.isin(df_amiodarone.hisidb.unique())]

    amiodarone = []
    for i in tqdm(df_warfarin_use.index):
        hisidb = df_warfarin_use.loc[i, 'hisidb']
        dt_ref = df_warfarin_use.loc[i, 'execute_time_date']

        df_tmp = df_amiodarone[
            (df_amiodarone.hisidb == hisidb) & (df_amiodarone.execute_time_date <= dt_ref)].sort_values(
            by=['execute_time_date'])
        if len(df_tmp) > 0:
            drug_dosage = df_tmp.iloc[-1, :].drug_dosage
            amiodarone.append(drug_dosage)
        else:
            amiodarone.append(.0)

    df_warfarin_keep.loc[:, 'amiodarone_dosage'] = [0] * len(df_warfarin_keep)
    df_warfarin_use.loc[:, 'amiodarone_dosage'] = amiodarone

    df_warfarin = pd.concat([df_warfarin_keep, df_warfarin_use])
    df_warfarin.reset_index(drop=True, inplace=True)

    # ------------------ 止血药 ------------------
    hemo_drug_names_and_new_col_name = [(item[0], str(item[1][0])) for item in HEMO_DRUG_NAME_AND_IDS]

    for name, col in hemo_drug_names_and_new_col_name:
        df_hemo = drug_name_2_ts_data[name]

        if len(df_hemo) == 0:
            df_warfarin[col] = 0
            continue

        df_warfarin_keep = df_warfarin[~df_warfarin.hisidb.isin(df_hemo.hisidb.unique())]
        df_warfarin_use = df_warfarin[df_warfarin.hisidb.isin(df_hemo.hisidb.unique())]

        hemo_drugs_use = []
        for i in tqdm(df_warfarin_use.index):
            hisidb = df_warfarin_use.loc[i, 'hisidb']
            dt_ref = df_warfarin_use.loc[i, 'execute_time_date']

            df_tmp = df_hemo[(df_hemo.hisidb == hisidb) & (df_hemo.execute_time_date == dt_ref)]
            if len(df_tmp) == 1 and '停' not in df_tmp.iloc[0, :].sign:
                hemo_drugs_use.append(1)
            elif len(df_tmp) > 1:
                print(hisidb)
            else:
                hemo_drugs_use.append(0)

        assert len(hemo_drugs_use) == len(df_warfarin_use)

        df_warfarin_use[col] = hemo_drugs_use
        df_warfarin_keep[col] = [0] * len(df_warfarin_keep)

        df_warfarin = pd.concat([df_warfarin_use, df_warfarin_keep])
        df_warfarin.reset_index(drop=True, inplace=True)

    print('------------\n')

    return df_basic, df_warfarin, df_test


def get_test_info(df_test):
    df_test.columns = [col.lower() for col in df_test.columns]
    print('----TEST----')

    # 化验数值处理
    df_test.test_value = df_test.test_value.apply(convert_float)

    # 数值类型转换
    df_test.hisidb = df_test.hisidb.apply(lambda x: x if pd.isna(x) else int(x))
    df_test.bah = df_test.bah.apply(lambda x: x if pd.isna(x) else int(x))
    df_test.ida = df_test.ida.apply(lambda x: x if pd.isna(x) else int(x))
    df_test.is_normal = df_test.is_normal.apply(lambda x: x if pd.isna(x) else int(x))

    # Convert date columns
    df_test['report_time'] = pd.to_datetime(df_test['report_time'])
    df_test['sample_time'] = pd.to_datetime(df_test['sample_time'])

    df_test['report_time_date'] = pd.to_datetime(df_test.report_time.apply(lambda x: x.date()))

    # Drop duplicated
    df_test.sort_values('report_time', inplace=True)  # sort by report_time
    df_test.drop_duplicates(subset=['hisidb', 'report_time_date', 'ida'], keep='last', inplace=True)
    print(f'Drop duplicated: {df_test.hisidb.nunique(), len(df_test)}\n')

    return df_test


def combine_data(df_basic, df_drug, df_test):
    print('----COMBINE----')

    # 基于华法林用药数据生成化验指标df
    df_drug_basic = pd.merge(df_drug, df_basic, on=['hisidb'])
    print(f'Merge drug basic: {df_drug_basic.hisidb.nunique(), len(df_drug_basic)}\n')
    df_drug_basic.set_index(['hisidb', 'execute_time_date'], inplace=True)

    columns_multi_index = ['hisidb', 'report_time_date']

    for name, ida in tqdm(TEST_NAME_2_IDA.items()):
        df_test_sub = df_test[df_test.ida == int(ida)]

        df_to_join = df_test_sub.set_index(columns_multi_index)
        df_to_join.index.names = ['hisidb', 'execute_time_date']

        columns_keep = ['test_value', 'is_normal']
        columns_new = [ida, ida + '_is_normal']
        if ida == '5211':  # INR
            columns_keep.extend(['report_time', 'sample_time'])
            columns_new.extend(['inr_report_time', 'inr_sample_time'])

        df_to_join = df_to_join[columns_keep]
        df_to_join.columns = columns_new

        df_drug_basic = df_drug_basic.join(df_to_join)

    # Sort index
    df_drug_basic.sort_index(inplace=True)
    columns_test = list(TEST_NAME_2_IDA.values())
    columns_test_is_normal = [item + '_is_normal' for item in columns_test]

    def _fillna_test(df_sub):
        df_sub[columns_test + columns_test_is_normal] = df_sub[columns_test + columns_test_is_normal].fillna(
            method='ffill')

        # 化验值补0.
        df_sub[columns_test] = df_sub[columns_test].fillna(.0)
        # 是否正常补2.
        df_sub[columns_test_is_normal] = df_sub[columns_test_is_normal].fillna(2.)

        return df_sub

    df_final = df_drug_basic.groupby('hisidb', as_index=False).apply(_fillna_test)
    df_final.reset_index(drop=False, inplace=True)
    print(f'Final: {df_final.hisidb.nunique(), len(df_final)}\n')

    # 过滤 - 手术后只测了一次INR的患者
    hisidb_to_delete = []
    for hisidb, df_sub in df_final.groupby('hisidb', as_index=False):
        surgery_end_time = df_sub.iloc[0, :].surgery_end_time
        is_valve_replace = df_sub.iloc[0, :].is_valve_replace

        if is_valve_replace == 0 or surgery_end_time == 0:
            continue

        df_after = df_sub[df_sub.inr_report_time >= surgery_end_time]

        num_inr_test = df_after.inr_report_time.nunique()
        if num_inr_test == 1 and len(df_after) > 1:
            hisidb_to_delete.append(hisidb)

    df_final = df_final[~df_final.hisidb.isin(hisidb_to_delete)]
    print(f'Filter only one inr result after surgery: {df_final.hisidb.nunique(), len(df_final)}\n')

    # 过滤 - 一次INR多次用药，药量非交替使用的患者
    hisidb_to_delete = set()
    for hisidb, df_sub in df_final.groupby('hisidb', as_index=False):
        exe_times = df_sub['execute_time_date'].values
        inr_times = df_sub['inr_report_time'].values
        drug_dosages = df_sub['drug_dosage'].values

        for execute_time, inr_report_time in zip(exe_times, inr_times):
            if pd.isna(inr_report_time):
                continue

            if (pd.to_datetime(execute_time) - pd.to_datetime(inr_report_time)).days > 2:
                idx_times = [i for i, _time in enumerate(inr_times) if _time == inr_report_time]
                left, right = idx_times[0], idx_times[-1] + 1

                if right - left > 2:
                    dosages = drug_dosages[left:right]

                    if min(dosages) > 0:
                        if not is_alternate(dosages) and len(set(dosages)) != 1:
                            hisidb_to_delete.add(hisidb)
    df_final = df_final[~df_final.hisidb.isin(hisidb_to_delete)]
    print(f'Filter no alternate dosage: {df_final.hisidb.nunique(), len(df_final)}\n')
    print('------------\n')

    return df_final


def postprocess(df):
    # 胺碘酮用药单位错误
    df.loc[:, 'amiodarone_dosage'] = df.amiodarone_dosage.apply(float)
    df.loc[:, 'amiodarone_dosage'] = df.amiodarone_dosage.apply(lambda x: x if x < 1000 else x / 1000)

    # 性别转01
    df.gender = df.gender.map({'男': 1, '女': 0})

    # 基因型映射
    df.vokorc1 = df.vokorc1.map({'N/A': 0, '0': 0, 'AA': 1, 'GA': 2, 'GG': 3})
    df.cyp2c9 = df.cyp2c9.map({'0': 0, '*1/*1': 1, '*1/*3': 2, '*1/*2': 3, '*3/*3': 4})
    df.cyp4f2 = df.cyp4f2.map({0: 0, '0': 0, 'TT': 1, 'CT': 2, 'CC': 3})

    # 删除重复列
    df = df.loc[:, ~df.columns.duplicated()].copy()

    # 删除INR > 10的患者
    df.loc[:, '5211'] = df['5211'].apply(float)
    hisidb_to_delete = df[df['5211'] > 10].hisidb.unique()
    df = df[~df.hisidb.isin(hisidb_to_delete)]
    print(f'Filter patients with INR more than 10: {df.hisidb.nunique(), len(df)}\n')

    # 删除出院病区不在目标病区的患者
    df_tmp = df.sort_values('execute_time').groupby('hisidb').tail(1)
    hisidb_to_delete = df_tmp[~df_tmp.ward.isin(WARD_TARGET)].hisidb.unique()
    df = df[~df.hisidb.isin(hisidb_to_delete)]
    print(f'Filter patients not in target wards when discharge: {df.hisidb.nunique(), len(df)}\n')

    # HISIDB转为int
    df.hisidb = df.hisidb.astype(int)

    df.fillna(0, inplace=True)

    return df


def get_drug_info_trial(df_drug):
    df_drug.columns = [col.lower() for col in df_drug.columns]
    print('----DRUG----')
    print(f'Original: {df_drug.hisidb.nunique(), len(df_drug)}\n')

    # 时间列类型转换
    df_drug['execute_time'] = pd.to_datetime(df_drug['execute_time'])  # str -> datetime
    df_drug['order_time'] = pd.to_datetime(df_drug['order_time'])  # str -> datetime

    # 生成执行时间、医嘱时间的日期的列
    df_drug['execute_time_date'] = pd.to_datetime(df_drug.execute_time.apply(lambda x: x.date()))  # 仅保留日期
    df_drug['order_time_date'] = pd.to_datetime(df_drug.order_time.apply(lambda x: x.date()))  # 仅保留日期

    # 过滤 - drug_id为1的数据
    df_drug = df_drug[~(df_drug.drug_id == 1)]
    print(f'Filter drug_id = 1: {df_drug.hisidb.nunique(), len(df_drug)}\n')

    # 填充 - memo为空的填补“执行”
    df_drug.memo = df_drug.memo.fillna('执行')

    # 过滤 - 国产用药的患者
    hisidb_to_delete = df_drug[df_drug.drug_id == 2412].hisidb.unique()
    df_drug = df_drug[~df_drug.hisidb.isin(hisidb_to_delete)]
    print(f'Filter homegrown warfarin patients: {df_drug.hisidb.nunique(), len(df_drug)}\n')

    # 过滤 - 去过重症监护室/急诊的患者
    hisidb_to_delete = df_drug[df_drug.bqdm.isin(WARD_SEVERE)].hisidb.unique()
    df_drug = df_drug[~df_drug.hisidb.isin(hisidb_to_delete)]
    print(f'Filter ICU patients: {df_drug.hisidb.nunique(), len(df_drug)}\n')

    # 过滤 - 在目标科室没有华法林用药记录的患者
    hisidb_to_keep = df_drug[(df_drug.drug_id == 2258) & (df_drug.bqdm.isin(WARD_TARGET))].hisidb.unique()
    df_drug = df_drug[df_drug.hisidb.isin(hisidb_to_keep)]
    print(f'Filter none target data: {df_drug.hisidb.nunique(), len(df_drug)}\n')

    # ====================== 生成每个药品的时间序列 ======================
    drug_name_2_ts_data = {}
    for name, func in DRUG_NAME_2_EXTRACT_FUNC.items():
        print(name)
        # 获取可修改医嘱parser
        modify_order_parser = DRUG_NAME_2_MODIFY_ORDER_PARSER.get(name, None)
        # 匹配对应药品的数据
        df_single_drug = func(df_drug)
        # memo包含‘停’的数据 = 停药医嘱
        df_memo_stop = df_single_drug[(~df_single_drug.memo.isna()) & (df_single_drug.memo.str.contains('停'))]
        df_other = df_single_drug[~df_single_drug.index.isin(df_memo_stop.index)]
        # 执行用药
        df_execute = df_other[df_other.yzlb == '药品']
        # 可修改医嘱
        df_order = df_other[~(df_other.yzlb == '药品')]

        # --------------- 长嘱、临嘱、可修改医嘱整合 ---------------
        hisidb_sum_host = set()

        # 新增一列sign, 表示此条数据属于哪类别：临嘱，长嘱，可修改医嘱，填补，memo停
        df_execute['sign'] = SIGN['default']

        RowOrder = namedtuple('Row', ['execute_type', 'drug_dosage', 'drug_unit', 'ward'])
        df_drug_host = []
        for hisidb, df_sub_drug in df_execute.groupby('hisidb', as_index=False):
            # ---------- 获取可修改医嘱的信息 ----------
            df_sub_order = df_order[df_order.hisidb == hisidb].sort_values('order_time')
            # 解析可修改医嘱
            order_time_2_op = defaultdict(list)
            if modify_order_parser:  # 有可修改医嘱
                for i in df_sub_order.index:
                    order_date = df_sub_order.loc[i, 'order_time_date']
                    order_text = df_sub_order.loc[i, 'drug_name'].strip().lower()
                    drug_unit = df_sub_order.loc[i, 'drug_unit']
                    ward = df_sub_order.loc[i, 'bqdm']

                    execute_type, drug_dosage = modify_order_parser(order_text)
                    if execute_type is None:
                        print(order_text)
                        continue

                    time_res = time_conversion_trial(order_text)

                    if isinstance(time_res, list):
                        for ts in time_res:
                            order_time_2_op[ts].append(RowOrder(execute_type, drug_dosage, drug_unit, ward))
                    else:
                        order_time_2_op[time_res].append(RowOrder(execute_type, drug_dosage, drug_unit, ward))

            # ---------- 用药数据填补 ----------
            df_sub_drug = df_sub_drug.sort_values(by=['execute_time_date'])

            # 存在同一天多次用药的数据，聚合
            columns_2_agg = {col: 'first' for col in df_sub_drug.columns if col != 'execute_time_date'}
            columns_2_agg['drug_dosage'] = lambda x: x.tolist()
            columns_2_agg['yzlx'] = lambda x: x.tolist()

            df_sub_group = df_sub_drug.groupby('execute_time_date').agg(columns_2_agg)

            if name == '华法林':  # 仅华法林填补时间
                # interpolation
                df_sub = df_sub_group.asfreq('D')
                df_sub.reset_index(drop=False, inplace=True)

                # ffill方式填充的列
                columns_fillna = [col for col in df_sub.columns if col not in ['drug_dosage', 'sign']]

                # ffill空值填充
                df_sub[columns_fillna] = df_sub[columns_fillna].fillna(method='ffill')  # ffill for other columns
                df_sub.drug_dosage = df_sub.drug_dosage.fillna(0)  # 0 for drug_dosage
                df_sub.sign = df_sub.sign.fillna(SIGN['fill'])

                # memo停药 代替空值填充的sign
                df_memo_stop_sub = df_memo_stop[df_memo_stop.hisidb == hisidb]
                df_sub.loc[(df_sub.sign == SIGN['fill']) & (
                    df_sub.execute_time_date.isin(df_memo_stop_sub.execute_time_date)), 'sign'] = SIGN['memo_stop']
            else:
                df_sub = df_sub_group.reset_index(drop=False, inplace=False)

            # ---------- 按天整理用药数据 ----------
            drug_data = []
            for dt, df_sub_sub in df_sub.groupby('execute_time_date', as_index=False):
                if modify_order_parser and dt in order_time_2_op:  # 有可修改医嘱
                    orders = order_time_2_op[dt]
                    if len(orders) == 1:  # 只有一条可修改医嘱
                        row_order = orders[0]
                        if row_order.execute_type in [0, 1]:  # 停药 or 调药
                            drug_data.append([hisidb,
                                              dt,
                                              dt,  # 停药/调药没有执行时间，用dt占位
                                              row_order.drug_dosage,
                                              row_order.drug_unit,
                                              row_order.ward,
                                              SIGN['cancel'] if row_order.execute_type == 0 else SIGN['modify']])
                        else:
                            raise Exception(f'Unexpected execution type: {row_order.execute_type} of {hisidb}')
                    else:  # 多条可修改医嘱
                        for row_order in orders:
                            if row_order.execute_type == 0:  # 停药优先级高于调药，多个调药取最后一个，有一条停药就跳出循环
                                drug_data.append([hisidb,
                                                  dt,
                                                  dt,  # 停药没有执行时间，用dt占位
                                                  row_order.drug_dosage,
                                                  row_order.drug_unit,
                                                  row_order.ward,
                                                  SIGN['cancel']])
                                break
                        else:
                            drug_data.append([hisidb,
                                              dt,
                                              dt,  # 调药没有执行时间，用dt占位
                                              row_order.drug_dosage,
                                              row_order.drug_unit,
                                              row_order.ward,
                                              SIGN['modify']])
                else:  # 没有可修改医嘱
                    row_data = df_sub_sub.iloc[0, :]

                    if row_data.drug_dosage == 0:  # 填充数据
                        drug_data.append([hisidb,
                                          dt,
                                          dt,  # 没有执行时间，用dt占位
                                          row_data.drug_dosage,
                                          row_data.drug_unit,
                                          row_data.bqdm,
                                          row_data.sign])
                    elif len(row_data.drug_dosage) == 1:  # 只有一条执行用药
                        order_type = row_data.yzlx[0]
                        if order_type == '长嘱':
                            sign = SIGN['long_order']
                        elif order_type == '临嘱':
                            sign = SIGN['short_order']
                        else:
                            raise Exception(f'Unvalid order type {order_type}')

                        drug_data.append([hisidb,
                                          dt,
                                          row_data.execute_time,
                                          row_data.drug_dosage[0],
                                          row_data.drug_unit,
                                          row_data.bqdm,
                                          sign])
                    else:  # 多条执行用药  删除
                        # order_types = row_data.yzlx
                        # 一条临嘱，一条长嘱，药量相加
                        # if len(order_types) == 2 and '临嘱' in order_types and '长嘱' in order_types:
                        #     _drug_dosage = sum(row_data.drug_dosage)
                        #     _drug_unit = row_data.drug_unit
                        #     _execute_time = row_data.execute_time
                        #     _ward = row_data.bqdm  # 病区取第一个，理论上一样
                        #     drug_data.append([hisidb,
                        #                       dt,
                        #                       _execute_time,
                        #                       _drug_dosage,
                        #                       _drug_unit,
                        #                       _ward,
                        #                       SIGN['sum']])
                        #     hisidb_sum_host.add(hisidb)
                        # else:  # 多条临嘱或多条长嘱，删除
                        # _drug_dosage = sum(row_data.drug_dosage)
                        # _drug_unit = row_data.drug_unit
                        # _execute_time = row_data.execute_time
                        # _ward = row_data.bqdm  # 病区取第一个，理论上一样
                        # drug_data.append([hisidb,
                        #                   dt,
                        #                   _execute_time,
                        #                   _drug_dosage,
                        #                   _drug_unit,
                        #                   _ward,
                        #                   SIGN['sum']])
                        # hisidb_sum_host.add(hisidb)
                        drug_data.append([hisidb, None, None, None, None, None, None])

            assert len(drug_data) == df_sub.execute_time_date.nunique()

            df_drug_data = pd.DataFrame(data=drug_data,
                                        columns=['hisidb', 'execute_time_date', 'execute_time', 'drug_dosage',
                                                 'drug_unit', 'ward', 'sign'])

            df_drug_host.append(df_drug_data)

        if len(df_drug_host) == 0:
            drug_name_2_ts_data[name] = []
            continue

        df_single_drug = pd.concat(df_drug_host)
        df_single_drug.reset_index(drop=True, inplace=True)

        # 过滤 - 同一天包含多条长嘱或多条临嘱的患者
        hisidb_to_delete = df_single_drug[df_single_drug.ward.isna()].hisidb.unique()
        df_single_drug = df_single_drug[~df_single_drug.hisidb.isin(hisidb_to_delete)]
        print(
            f'Filter patients with multi orders on the same day: {df_single_drug.hisidb.nunique(), len(df_single_drug), len(hisidb_sum_host)}\n')

        drug_name_2_ts_data[name] = df_single_drug

    # ====================== 华法林 ======================
    df_warfarin = drug_name_2_ts_data['华法林']
    print(f'Warfarin: {df_warfarin.hisidb.nunique(), len(df_warfarin)}')

    df_to_return_tmp = df_warfarin.copy(deep=True)

    # 转换 - 小于0.5 and 不等于0的药量归为0.5mg
    df_warfarin.drug_dosage = df_warfarin.drug_dosage.apply(lambda x: x if (x == 0) or (x >= 0.5) else 0.5)

    # 过滤 - 恢复室前后都用过华法林的
    hisidb_to_delete = []
    for hisidb, df_sub in df_warfarin.groupby('hisidb', as_index=False):
        wards = df_sub.sort_values('execute_time_date').ward.values

        num_inter = len([w for w in wards if w in WARD_RECOVERY])

        if num_inter > 0 and wards[0] not in WARD_RECOVERY and wards[-1] not in WARD_RECOVERY:
            hisidb_to_delete.append(hisidb)
    df_warfarin = df_warfarin[~df_warfarin.hisidb.isin(hisidb_to_delete)]
    print(f'Filter recovery room patients who use warfarain before surgery: {df_warfarin.hisidb.nunique(), len(df_warfarin)}')

    # # 过滤 - 恢复室的数据
    # df_warfarin = df_warfarin[~df_warfarin.ward.isin(WARD_RECOVERY)]
    # print(f'Filter recovery room data: {df_warfarin.hisidb.nunique(), len(df_warfarin)}')

    # 删除用药次数小于3或大于15的患者数据
    # df_tmp = df_warfarin[df_warfarin.drug_dosage != 0]
    hisidb_to_delete = [hisidb for hisidb, sign in ((df_warfarin.hisidb.value_counts() < 3) | (df_warfarin.hisidb.value_counts() > 15)).items() if sign]
    df_warfarin = df_warfarin[~df_warfarin.hisidb.isin(hisidb_to_delete)]
    print(f'Filter patients times <3 or >15: {df_warfarin.hisidb.nunique(), len(df_warfarin)}')

    # 过滤 - 药量为0的比例>0.5
    df_tmp = df_warfarin.copy(deep=True)
    df_tmp['ratio'] = df_tmp.groupby('hisidb')['drug_dosage'].transform(lambda x: (x == 0).sum() / len(x))
    df_tmp.drop_duplicates('hisidb', inplace=True)

    hisidb_to_delete = df_tmp.loc[df_tmp.ratio > 0.5, 'hisidb'].values
    df_warfarin = df_warfarin[~df_warfarin.hisidb.isin(hisidb_to_delete)]
    print(f'Filter 0 ratio > 0.5: {df_warfarin.hisidb.nunique(), len(df_warfarin)}')

    # 过滤 - 不符合药量规则患者数据（不能被0.75整除）
    hisidb_to_delete = df_warfarin[((df_warfarin.drug_dosage > 0) & (df_warfarin.drug_dosage % 0.75 != 0))].hisidb.unique()
    df_warfarin = df_warfarin[~df_warfarin.hisidb.isin(hisidb_to_delete)]
    print(f'Filter patients with unnormal dosage: {df_warfarin.hisidb.nunique(), len(df_warfarin)}')

    # 过滤 - 不符合药量规则患者数据（药量不能大于9mg）
    hisidb_to_delete = df_warfarin[df_warfarin.drug_dosage > 9].hisidb.unique()
    df_warfarin = df_warfarin[~df_warfarin.hisidb.isin(hisidb_to_delete)]
    print(f'Filter patients with dosage more than 9mg: {df_warfarin.hisidb.nunique(), len(df_warfarin)}\n')

    # --------------------------胺碘酮--------------------------
    df_amiodarone = drug_name_2_ts_data['胺碘酮']
    print(f'Amiodarone: {df_amiodarone.hisidb.nunique(), len(df_amiodarone)}\n')

    # 转换 - 按单位同一药量
    if len(df_amiodarone) > 0:
        df_amiodarone['drug_dosage'] = df_amiodarone.apply(lambda x: x['drug_dosage'] * 1000 if x['drug_unit'] == 'g' else x['drug_dosage'], axis=1)

    # ------------------ 胺碘酮最近一次用药 -----------------
    df_warfarin_keep = df_warfarin[~df_warfarin.hisidb.isin(df_amiodarone.hisidb.unique())]
    df_warfarin_use = df_warfarin[df_warfarin.hisidb.isin(df_amiodarone.hisidb.unique())]

    amiodarone = []
    for i in tqdm(df_warfarin_use.index):
        hisidb = df_warfarin_use.loc[i, 'hisidb']
        dt_ref = df_warfarin_use.loc[i, 'execute_time_date']

        df_tmp = df_amiodarone[
            (df_amiodarone.hisidb == hisidb) & (df_amiodarone.execute_time_date <= dt_ref)].sort_values(
            by=['execute_time_date'])
        if len(df_tmp) > 0:
            drug_dosage = df_tmp.iloc[-1, :].drug_dosage
            amiodarone.append(drug_dosage)
        else:
            amiodarone.append(.0)

    df_warfarin_keep.loc[:, 'amiodarone_dosage'] = [0] * len(df_warfarin_keep)
    df_warfarin_use.loc[:, 'amiodarone_dosage'] = amiodarone

    df_warfarin = pd.concat([df_warfarin_keep, df_warfarin_use])
    df_warfarin.reset_index(drop=True, inplace=True)

    # ------------------ 止血药 ------------------
    hemo_drug_names_and_new_col_name = [(item[0], str(item[1][0])) for item in HEMO_DRUG_NAME_AND_IDS]

    for name, col in hemo_drug_names_and_new_col_name:
        df_hemo = drug_name_2_ts_data[name]

        if len(df_hemo) == 0:
            df_warfarin[col] = 0
            continue

        df_warfarin_keep = df_warfarin[~df_warfarin.hisidb.isin(df_hemo.hisidb.unique())]
        df_warfarin_use = df_warfarin[df_warfarin.hisidb.isin(df_hemo.hisidb.unique())]

        hemo_drugs_use = []
        for i in tqdm(df_warfarin_use.index):
            hisidb = df_warfarin_use.loc[i, 'hisidb']
            dt_ref = df_warfarin_use.loc[i, 'execute_time_date']

            df_tmp = df_hemo[(df_hemo.hisidb == hisidb) & (df_hemo.execute_time_date == dt_ref)]
            if len(df_tmp) == 1 and '停' not in df_tmp.iloc[0, :].sign:
                hemo_drugs_use.append(1)
            elif len(df_tmp) > 1:
                print(hisidb)
            else:
                hemo_drugs_use.append(0)

        assert len(hemo_drugs_use) == len(df_warfarin_use)

        df_warfarin_use[col] = hemo_drugs_use
        df_warfarin_keep[col] = [0] * len(df_warfarin_keep)

        df_warfarin = pd.concat([df_warfarin_use, df_warfarin_keep])
        df_warfarin.reset_index(drop=True, inplace=True)

    print('------------\n')

    return df_warfarin, df_to_return_tmp


def main():
    root = 'C:\work\wdp\data\database'
    path_basic_str = os.path.join(root, 'BD_BASE_KNYW042209_202404221657.csv')
    path_test_str = os.path.join(root, 'BD_LIS_KNYW_RESULT042209_202404221659.csv')
    path_drug_str = os.path.join(root, 'BD_DRUG_KNYW_DETAIL051515_202405200849.csv')
    path_roll_inout_str = os.path.join(root, 'BD_ZCJL_KNYW051515_202405171318.csv')
    # output_path_str = os.path.join('../../data/interim', 'df_original_19_24.csv')
    output_path_str = os.path.join('../../data/interim', 'df_original_19_24_new.csv')

    # 基本信息、化验、用药
    df_basic = get_basic_info(path_basic_str)

    df_test = get_test_info(path_test_str)
    df_basic, df_drug, df_test = get_drug_info(path_drug_str, df_basic, df_test)

    df = combine_data(df_basic, df_drug, df_test)

    df_final = postprocess(df)

    print(f'Basic data file: {path_basic_str}')
    print(f'Test data file: {path_test_str}')
    print(f'Drug data file: {path_drug_str}')
    print(f'Saving to {output_path_str}')

    df_final.to_csv(output_path_str, index=False, header=True, encoding='utf8')

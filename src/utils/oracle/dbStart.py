#!/usr/bin/python
# -*- coding: UTF-8 -*-

import os
import sys
sys.path.append(os.path.dirname(__file__))
import time
import logging
import configparser
import numpy as np
import pandas as pd

from oracle_conn import DBPool


class DBProcess:
    def __init__(self, config, oracle_env):
        '''
        :param conf: 配置文件
        '''
        self.pool = DBPool(config, oracle_env)

    def insert_many_sql(self, df, db_name, table_name):
        '''
        批量insert sql拼接
        :param df:
        :param db_name:
        :param table_name:
        :return:
        '''
        data = df.replace(np.nan, '')
        keys = ','.join(data.iloc[0, :].keys())
        values = ':' + ',:'.join(str(i) for i in range(1, len(data.dtypes) + 1))
        insert_sql = "insert into %s.%s (%s) VALUES(%s)"
        ins_sql = insert_sql % (db_name, table_name, keys, values)
        datas = data.values.tolist()
        return ins_sql, datas

    def process_st(self, sql, df, db_name, table_name, process_type='insert'):
        '''
        该方法对于insert操作，直接传dataframe, 对于select和其他操作，直接传sql
        :param sql: select操作
        :param df: insert 操作
        :param db_name: 操作库名
        :param table_name: 操作表名
        :param process_type: 操作类型
        :return:
        '''
        res = ''
        if process_type == 'insert':
            if df is not None:
                sql, dat = self.insert_many_sql(df, db_name, table_name)
                # print(sql)
                if dat:
                    res = self.pool.execute_many_sql(sql, dat)  # 批量插入
        elif process_type == 'select':
            res = self.pool.select_sql(sql)
        else:
            res = self.pool.execute_sql(sql)
        return res


# 起始 调用方法
def start_main(oracle_env, sql, df, db_name, table_name, process_type, conf):
    '''
    调用类方式
    :param oracle_env:
    :param sql:
    :param df:
    :param db_name:
    :param table_name:
    :param process_type:
    :param conf:
    :return:
    '''
    start = time.process_time()

    # 创建连接池
    pro = DBProcess(conf, oracle_env)

    end1 = time.process_time()
    consume = (end1 - start) * 1000
    # print("创建连接池花费时间：", consume)

    # 具体处理
    res = pro.process_st(sql=sql, df=df, db_name=db_name, table_name=table_name, process_type=process_type)

    end2 = time.process_time()
    consume_sum = (end2 - start) * 1000
    ext_time = consume_sum - consume
    # print("总耗时： ", consume_sum)
    log_str = "Time to create connection pool: %f ms, Time to execute sql: %f ms" % (consume, ext_time)
    logging.debug(log_str)
    # print(res)
    return res


if __name__ == '__main__':
    # 读取配置文件
    # conf = configparser.ConfigParser()
    # conf.read('./config.conf')
    # # # 输入数据格式
    # with open('oracle.json') as f:
    #     js = json.load(f)
    # # # 执行
    # # main(js)
    import datetime

    now = datetime.datetime.now()
    print(now)
    data = [['111', 111, now, '20220036', now, '20220036'],
            ['111', 222, now, '20220036', now, '20220036'],
            ['222', 333, now, '20220036', now, '20220036'],
            ['333', 4440, now, '20220036', now, '20220036'],
            ['444', 205, now, '20220036', now, '20220036']]
    df = pd.DataFrame(data, columns=['patient_id', 'doctor_id', 'create_date',
                                     'create_user', 'update_date', 'update_user'])
    print(df.head())
    sql = ''
    start_main(sql, df, "ODS20220036", "XD_MODEL_RESULT_TEST", 'insert')

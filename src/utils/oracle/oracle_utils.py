# -*- coding: utf-8 -*-
# @Time    : 2022/5/26 13:22
# @Author  : Aiwei
# @FileName: oracle_utils.py
import os
import sys
import logging
import configparser

CUR_DIR = os.path.abspath(os.path.dirname(__file__))

sys.path.append(CUR_DIR)
from dbStart import start_main


class OracleUtils(object):
    def __init__(self, config_path, env):
        # 获取配置参数
        if env == 'REAL':
            self.oracle_env = 'oracle_prod'
        elif env == 'TEST':
            self.oracle_env = 'oracle_test'
        elif env == 'ODS':
            self.oracle_env = 'oracle_dev'
        else:
            raise Exception(f'{env} do not exist in configuration')

        self.conf = configparser.ConfigParser()
        self.conf.read(config_path, encoding='utf-8')

        self.db_name = self.conf.get(self.oracle_env, 'db_name')

    def create_table_in_database(self, sql, table_name, db_name=None):
        """
        Description: 按照sql创建数据库表格
        Args:sql_path(R): sql对应的txt文档路径
        """
        # 数据表创建
        if db_name is None:
            db_name = self.db_name
        # sql = ''
        # with open(sql_path, 'r') as f:
        #     lines = f.readlines()
        #     for line in lines:
        #         sql = sql + line
        # sql = sql.replace('\n', ' ')
        start_main(self.oracle_env, sql, None, db_name, table_name, 'create', self.conf)

    def select_from_database(self, sql, table_name, db_name=None):
        """
        数据查询
        """
        # 数据查询与判断---------------------------------
        if db_name is None:
            db_name = self.db_name
        df = start_main(self.oracle_env, sql, None, db_name, table_name, 'select', self.conf)
        return df

    def insert_to_database(self, df_data, table_name, db_name=None):
        if db_name is None:
            db_name = self.db_name
        sql = ''  # 插入语句自动构建
        res = start_main(self.oracle_env, sql, df_data, db_name, table_name, 'insert', self.conf)
        logging.info(res)

    def update_to_database(self, sql, table_name, db_name=None):
        if db_name is None:
            db_name = self.db_name
        start_main(self.oracle_env, sql, None, db_name, table_name, 'update', self.conf)

    def get_sql_from_txt(self, sql_path):
        # 读取数据查询sql文件
        sql = ''
        with open(sql_path, 'r') as f:
            lines = f.readlines()
            for line in lines:
                sql = sql + line
        # sql = sql.replace('\n', ' ').replace("INPUT EMRIDB", str(emridb))
        return sql

    # def oracle_result_to_json(self, result):
    #     # 结果转为json
    #     result_json = result.to_dict(orient='records')
    #     from pandas._libs.tslibs.timestamps import Timestamp
    #     for item in result_json:
    #         for k, v in item.items():
    #             if isinstance(v, Timestamp):
    #                 item[k] = int(time.mktime(v.to_pydatetime().timetuple())) * 1000
    #     # if result_json is not None and len(result_json) >0:
    #     #     logging.info(result_json)
    #     return result_json


if __name__ == '__main__':
    import datetime
    a = datetime.datetime.now().strftime("%Y-%m-%d, %H:%M:%S")
    print(a)
    sys.exit()
    # 数据库连接配置
    env = 'ODS'
    # dp = DBProcess(env=sys.argv[1]) # env
    sql_object = OracleUtils(env=env) #db_environment
    # 构建测试数据
    test_table_name = 'CCD_DSS_WDP_MODEL_LOG'
    # 创建空表
    # # 删除表
    # drop_sql = "drop table %s"%(test_table_name)
    # print("drop_sql sql is :\n {}".format(drop_sql))
    # sql_object.update_to_database(sql=drop_sql, table_name=test_table_name)
    # create_sql ="create table MAIN_DIAG_TABLE_TEST(hisidb number(10) primary key, name varchar(20) not null,age number(10) not null,gender varchar(20) not null)"
    # print("create_sql sql is :\n {}".format(create_sql))
    # sql_object.create_table_in_database(sql=create_sql, table_name=test_table_name)
    # 向表里插入数据
    # columns_list = ['hisidb', 'name', 'age', 'gender']
    # data_list = [[123456, "gcc", 27, "女"],
    #             [234567, "xy", 28, "女"],
    #             [345678, "yz", 24, "男"],
    #             [456789, "zs", 30, "男"]]
    # df = pd.DataFrame(
    #     {
    #         'HISIDB': ['45678'],
    #         'WARD': ['51病区'],
    #         'ADMISSION_TIME': ['2023-3-10'],
    #         'SURGERY_TIME': ['2023-4-15'],
    #         'SURGERY_NAME': ['瓣膜手术'],
    #         'KAFKA_MSG_TIME': ['2023-4-16 21:15:30'],
    #         'PREDICT_TIME': ['2023-4-16 21:18:45'],
    #         'ORIGIN_FEATURE': [json.dumps({'a': 1.5, 'b': 10.4, 'c': '现病史blabla'})],
    #         'FINAL_FEATURE': [json.dumps({'a': 15000, 'b': .104, 'c': '现病史processed'})],
    #         'PREDICT_RESULT': [json.dumps({'auc': 80.3, 'f1': 76.5})],
    #         'EXPAND_INFO': [None],
    #     }
    # )
    # test_df = pd.DataFrame(columns=columns_list, data=np.array(data_list))
    # sql_object.insert_to_database(df_data=df, table_name=test_table_name)

    # # 更新表数据
    # update_sql = '''update %s set age = 100 where hisidb = 123456'''%(test_table_name)
    # print("update_sql sql is :\n {}".format(update_sql))
    # sql_object.update_to_database(sql=update_sql, table_name=test_table_name)

    # 查询表数据
    select_sql = '''select * from %s where HISIDB = 45678'''%(test_table_name)
    print("select_sql sql is :\n {}".format(select_sql))
    df = sql_object.select_from_database(sql=select_sql, table_name=test_table_name)
    print(df)
    for item in df.values[0]:
        if isinstance(item, str):
            print(item)
        else:
            print(json.loads(item.read()))

    print("test done!")


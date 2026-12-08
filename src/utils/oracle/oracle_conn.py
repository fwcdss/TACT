# -*- coding: utf-8 -*-
# @Time    : 2022/4/25 17:04
# @Author  : Aiwei
# @FileName: oracle_conn.py

import cx_Oracle
import cx_Oracle as Oracle
from dbutils.pooled_db import PooledDB
import os
import configparser
import pandas as pd
import logging


class DBPool:
    pool = None
    oracle_env = None

    def __init__(self, config, oracle_env):
        self.conf = config
        DBPool.oracle_env = oracle_env
        DBPool.pool = self.get_pool(config, DBPool.oracle_env)
        # self.__conn = DBPool.pool.connection()

    # @staticmethod
    def get_pool(self, config, oracle_env):
        """根据配置文件信息获取Oracle数据库连接池"""
        # print('start Created get_pool!!')

        if DBPool.pool is None:
            # print('pool is None')
            host = config.get(oracle_env, 'host')
            port = config.get(oracle_env, 'port')
            user = config.get(oracle_env, 'user')
            password = config.get(oracle_env, 'password')
            service_name = config.get(oracle_env, 'service_name')
            try:
                os.environ['NLS_LANG'] = 'SIMPLIFIED CHINESE_CHINA.AL32UTF8'
                dsn = Oracle.makedsn(host, port, service_name=service_name)
                dsn = dsn.replace('=', '=(ENABLE=broken)(EXPIRE_TIME=10)', 1)
                pool = PooledDB(
                    Oracle,
                    mincached=5,  # 启动时至少创建的空闲的连接数
                    maxcached=10,  # 连接池中最多闲置的连接数
                    blocking=True,  # 无可用连接时，是否阻塞等待，true等待，false不等待然后报错 tooManyConnections
                    user=user,
                    password=password,
                    dsn=dsn)
                logging.info('Created oracle connection pool !!')
                # print('Created oracle connection pool !!')
            except Exception as e:
                pool = DBPool.pool
                print(e)
        else:
            pool = DBPool.pool
            # print('pool is connected')
        return pool

    def _get_conn(self):
        """建立连接和游标"""
        conn = DBPool.pool.connection()
        cursor = conn.cursor()
        return conn, cursor

    def _reset_pool(self, conn, cursor):
        """连接放回连接池"""
        cursor.close()
        conn.close()

    def _execute_sql(self, sql):
        conn, cursor = self._get_conn()
        cursor.execute(sql)
        return conn, cursor

    def select_sql(self, sql):
        conn, cur = self._get_conn()
        try:
            df = pd.read_sql(sql, conn)
            return df
        except Exception as e:
            raise Exception(e)
        finally:
            cur.close()
            conn.close()

    def insert_many_data(self, table_name, df):
        conn, cur = self._get_conn()
        try:
            df.to_sql(table_name, conn, if_exists='append', index=False)
            return "insert sucess"
        except Exception as e:
            raise Exception(e)
        finally:
            cur.close()
            conn.close()

    def fetch_all(self, sql):
        conn, cursor = self._execute_sql(sql)
        result = cursor.fetchall()
        self._reset_pool(conn, cursor)
        return result

    def execute_sql(self, sql):
        conn, cursor = self._execute_sql(sql)
        # print(sql)
        flag = 1
        try:
            conn.commit()
            return "process sucess!"
        except Exception as e:
            print('oracle 报错： ', e)
            conn.rollback()
            raise e
        finally:
            self._reset_pool(conn, cursor)

    # mysql 多条插入, 暂时不适用，输入数据格式需要改进,每次插入5000条
    def execute_many_sql(self, sql, lists):
        conn, cursor = self._get_conn()
        nums = len(lists)
        K = 5000
        res = ""
        try:
            if nums > K:
                n = nums // K
                for i in range(n):
                    arg = lists[i * K:(i + 1) * K]
                    cursor.executemany(sql, arg)
                arg = lists[n * K:]
                count = cursor.executemany(sql, arg)
                conn.commit()
                res = "insert data success............."
                return res
            else:
                count = cursor.executemany(sql, lists)
                conn.commit()
                return "insert data success............"
        except Exception as e:
            print(e)
            conn.rollback()
            raise e
        finally:
            self._reset_pool(conn, cursor)

    # 批量插入
    def execute_many(self, sql, lists):
        con, cur = self._get_conn()
        try:
            res = cur.executemany(sql, lists)
            con.commit()
            return res
        except Exception as e:
            print(e)
            con.rollback()
            raise e
        finally:
            self._reset_pool(con, cur)

    def del_pool(self):
        '''
        实例资源被回收时，关闭该连接池
        :return:
        '''
        self.pool.close()

    def reset_pool(self):
        pool = None
        host = self.conf.get(DBPool.oracle_env, 'host')
        port = self.conf.get(DBPool.oracle_env, 'port')
        user = self.conf.get(DBPool.oracle_env, 'user')
        password = self.conf.get(DBPool.oracle_env, 'password')
        service_name = self.conf.get(DBPool.oracle_env, 'service_name')
        try:
            os.environ['NLS_LANG'] = 'SIMPLIFIED CHINESE_CHINA.AL32UTF8'
            dsn = Oracle.makedsn(host, port, service_name=service_name)
            dsn = dsn.replace('=', '=(ENABLE=broken)(EXPIRE_TIME=10)', 1)
            pool = PooledDB(
                Oracle,
                mincached=5,  # 启动时至少创建的空闲的连接数
                maxcached=10,  # 连接池中最多闲置的连接数
                blocking=True,  # 无可用连接时，是否阻塞等待，true等待，false不等待然后报错 tooManyConnections
                user=user,
                password=password,
                dsn=dsn)
            logging.info('Created oracle connection pool !!')
        except Exception as e:
            pool = None
            print(e)

        if pool is not None:
            tmp_pool = DBPool.pool
            DBPool.pool = pool
            tmp_pool.close()

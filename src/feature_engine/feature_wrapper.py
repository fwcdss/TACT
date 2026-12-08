import os
import joblib
import numpy as np
import pandas as pd

from pandas import DataFrame
from abc import ABC, abstractmethod
from typing import List, Dict, Any
from argparse import Namespace
from sklearn import tree
from sklearn.linear_model import Lasso
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import MinMaxScaler, MaxAbsScaler, StandardScaler, RobustScaler, QuantileTransformer

MAX_VALUE = 100000


class BasicWrapper(ABC):
    def __init__(
            self,
            args: Namespace,
            columns: List[str],
            feature_config: dict,
            feat_idx: str,
            params: Dict[str, Any],
    ):
        self.args = args
        self.params = params
        self.encoder = self.build_encoder(params)
        self.feature_config = feature_config
        self.feat_idx = feat_idx
        self.feature_cols = feature_config[feat_idx]
        self.feature_cols_keep = list(set(columns).difference(self.feature_cols))

    @abstractmethod
    def build_encoder(self, params: Dict[str, Any]):
        pass

    def fit(self, df: DataFrame):
        self.encoder.fit(df[self.feature_cols].values)

    def transformer(self, df: DataFrame):
        x_tranformed = self.encoder.transform(df[self.feature_cols].values)
        continous_feature_df = pd.DataFrame(data=x_tranformed, columns=self.feature_cols, index=df.index)

        df_processed = pd.concat([df[self.feature_cols_keep], continous_feature_df], axis=1)
        return df_processed

    def update_feature_config(self):
        self.feature_config['feature_list'] = sorted(self.feature_config['feature_list'])

    def save(self, name):
        output_path = os.path.join(self.args.path.output_dir, name)
        joblib.dump(self.encoder, output_path)

    def load(self, path):
        self.encoder = joblib.load(path)


class OneHotEncoderWrapper(BasicWrapper):
    def __init__(self, **kwargs):
        super(OneHotEncoderWrapper, self).__init__(**kwargs)
        self.onehot_feature_cols = None

    def build_encoder(self, params: Dict[str, Any]):
        return OneHotEncoder(**params)

    def transformer(self, df: DataFrame):
        x_tranformed = self.encoder.transform(df[self.feature_cols].values).toarray()
        self.onehot_feature_cols = list(self.encoder.get_feature_names_out(self.feature_cols))
        onehot_feature_df = pd.DataFrame(data=x_tranformed, columns=self.onehot_feature_cols, index=df.index)
        df_processed = pd.concat([df[self.feature_cols_keep], onehot_feature_df], axis=1)
        return df_processed

    def update_feature_config(self):
        self.feature_config[self.feat_idx] = self.onehot_feature_cols
        feature_all_list = self.feature_config['feature_list']
        self.feature_config['feature_list'] = sorted(list(set(feature_all_list).difference(self.feature_cols)) + \
                                                     self.onehot_feature_cols)


class MinMaxScalarWrapper(BasicWrapper):
    def __init__(self, **kwargs):
        super(MinMaxScalarWrapper, self).__init__(**kwargs)

    def build_encoder(self, params: Dict[str, Any]):
        return MinMaxScaler(**params)


class MaxAbsScalarWrapper(MinMaxScalarWrapper):
    def __init__(self, **kwargs):
        super(MaxAbsScalarWrapper, self).__init__(**kwargs)

    def build_encoder(self, params: Dict[str, Any]):
        return MaxAbsScaler(**params)


class StandardScalarWrapper(BasicWrapper):
    def __init__(self, **kwargs):
        super(StandardScalarWrapper, self).__init__(**kwargs)

    def build_encoder(self, params: Dict[str, Any]):
        return StandardScaler(**params)


class RobustScalarWrapper(BasicWrapper):
    def __init__(self, **kwargs):
        super(RobustScalarWrapper, self).__init__(**kwargs)

    def build_encoder(self, params: Dict[str, Any]):
        return RobustScaler(**params)


class QuantileScalarWrapper(BasicWrapper):
    def __init__(self, **kwargs):
        super(QuantileScalarWrapper, self).__init__(**kwargs)

    def build_encoder(self, params: Dict[str, Any]):
        return QuantileTransformer(**params)


class LogNormalizationWrapper(BasicWrapper):
    def __init__(self, **kwargs):
        super(LogNormalizationWrapper, self).__init__(**kwargs)

    def build_encoder(self, params: Dict[str, Any]):
        pass

    def fit(self, df: DataFrame):
        pass

    def transformer(self, df: DataFrame):
        for col in self.feature_cols:
            df[col] = df.apply(lambda x: np.log(1 + x))

        return df


def tree_binning_boundary(x, y, params):
    """
    使用决策树对连续单变量x拟合目标变量
    获取最优分箱边界值列表，利用决策树生成的内部划分节点的阈值，作为分箱的边界
    :param x: 单变量
    :param y: 目标变量
    :return:
    """
    boundary = []
    x = x.values.reshape(-1, 1)
    y = y.values.reshape(-1, 1)

    clf = tree.DecisionTreeClassifier(
        criterion=params['criterion'],  # 信息熵最小化准则划分gini for CART或者entropy for ID3
        min_samples_leaf=params['min_samples_leaf'],  # 叶子节点样本数量最小占比0.1
    )
    clf.fit(x, y)

    n_nodes = clf.tree_.node_count  # 决策树的节点数
    children_left = clf.tree_.children_left  # node_count大小的数组，children_left[i] 表示第i个节点的左子节点
    children_right = clf.tree_.children_right  # node_count大小的数组，children_right[i] 表示第i个节点的右子节点
    threshold = clf.tree_.threshold  # node_count大小的数组, threshold[i] 表示第i个节点划分数据集的阈值

    for i in range(n_nodes):
        if children_left[i] != children_right[i]:  # 非叶节点
            boundary.append(threshold[i])

    boundary.sort()

    boundary[0] = boundary[0] - MAX_VALUE
    boundary[-1] = boundary[-1] + MAX_VALUE

    return boundary


class TreeBinningWrapper(BasicWrapper):
    """
    use tree to bin the continuous feature
    """

    def __init__(self, **kwargs):
        super(TreeBinningWrapper, self).__init__(**kwargs)
        self.feat_2_boundary = {}

    def build_encoder(self, params: Dict[str, Any]):
        pass

    def fit(self, df: DataFrame):
        for col in self.feature_cols:
            boundary = tree_binning_boundary(df[col], df[self.args.label_name], self.params)
            self.feat_2_boundary[col] = boundary

    def transformer(self, df: DataFrame):
        for col in self.feature_cols:
            boundary = self.feat_2_boundary[col]
            df[col] = pd.cut(df[col], boundary, labels=False, duplicates='drop')
            df[col] = df[col].astype('int')

        return df


class EqualFrequencyBinningWrapper(BasicWrapper):
    """
    use equal frequency to bin the continuous feature
    """

    def __init__(self, **kwargs):
        super(EqualFrequencyBinningWrapper, self).__init__(**kwargs)
        self.feat_2_boundary = {}
        self.feat_2_max = {}
        self.feat_2_min = {}

    def build_encoder(self, params: Dict[str, Any]):
        pass

    def fit(self, df: DataFrame):
        for col in self.feature_cols:
            if df[col].min() == 0:  # 对于大于等于0的列，0一般代表空值，0单独分为一个桶
                no_zero_df = df[df[col] > 0]
                boundary = list(
                    pd.qcut(no_zero_df[col], q=self.params['q'], labels=False, retbins=True, duplicates="drop")[1])
                boundary = [-MAX_VALUE] + boundary  # 0单独分为一个桶
                boundary[-1] = boundary[-1] + MAX_VALUE
            else:
                boundary = list(pd.qcut(df[col], q=self.params['q'], labels=False, retbins=True, duplicates="drop")[1])
                boundary[0] = boundary[0] - MAX_VALUE
                boundary[-1] = boundary[-1] + MAX_VALUE
            self.feat_2_boundary[col] = boundary
            self.feat_2_max[col] = df[col].max()
            self.feat_2_min[col] = df[col].min()

    def transformer(self, df: DataFrame):
        for col in self.feature_cols:
            boundary = self.feat_2_boundary[col]
            # df[col] = df[col].apply(lambda x: self.feat_2_max[col] if x > self.feat_2_max[col] else x)
            # df[col] = df[col].apply(lambda x: self.feat_2_min[col] if x < self.feat_2_min[col] else x)
            df[col] = pd.cut(df[col], boundary, labels=False, duplicates='drop')  # 默认左开右闭
            df[col] = df[col].astype('int')

        return df


class LassoFeatureSelectWrapper(BasicWrapper):
    """
    use lasso to select features
    """

    def __init__(self, **kwargs):
        super(LassoFeatureSelectWrapper, self).__init__(**kwargs)
        self.selected_name = None

    def build_encoder(self, params: Dict[str, Any]):
        return Lasso(**params)

    def fit(self, df: DataFrame):
        x, y = df[self.feature_cols].values, df[self.args.label_name].values
        self.encoder.fit(x, y)

        coef_dict = dict(zip(self.feature_cols, self.encoder.coef_.tolist()))
        select_name = [k for k, v in coef_dict.items() if v != 0]
        drop_list = [x for x in self.feature_cols if x not in select_name]
        print("Lasso deleted feature num is : {0}, \ndrop list is :".format(len(drop_list)), drop_list)

        self.selected_name = select_name

    def transformer(self, df: DataFrame):
        df_transformed = df[self.selected_name + self.feature_cols_keep + self.args.label_name]

        return df_transformed


class RandomForestFeatureSelectWrapper(BasicWrapper):
    """
    use random forest to select features
    """

    def __init__(self, **kwargs):
        super(RandomForestFeatureSelectWrapper, self).__init__(**kwargs)
        self.selected_name = None

    def build_encoder(self, params: Dict[str, Any]):
        return RandomForestClassifier(**params)

    def fit(self, df: DataFrame):
        x, y = df[self.feature_cols].values, df[self.args.label_name].values
        self.encoder.fit(x, y)

        importances_values = self.encoder.feature_importances_
        indices = np.argsort(importances_values)
        select_name = list(np.array(self.feature_cols)[indices[-self.args.rf_select_top_k:]])
        drop_list = [x for x in self.feature_cols if x not in select_name]
        print("RF deleted feature num is : {0}, \ndrop list is :".format(len(drop_list)), drop_list)

        self.selected_name = select_name

    def transformer(self, df: DataFrame):
        df_transformed = df[self.selected_name + self.feature_cols_keep + self.args.label_name]

        return df_transformed

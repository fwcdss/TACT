from copy import deepcopy
from src.feature_engine.feature_wrapper import *
from src.utils.tools import unpack_operation_info

NAME_2_OP = {
    'onehot': OneHotEncoderWrapper,
    'standard': StandardScalarWrapper,
    'treebinning': TreeBinningWrapper,
    'equalbinning': EqualFrequencyBinningWrapper,
    'maxminscalar': MinMaxScalarWrapper,
    'quantilescaler': QuantileScalarWrapper,
}


class FeatureEngine:
    """
    Feature engineering, inputs from DataLoader, outputs directly for training models
    """

    def __init__(
            self,
            args: Namespace,
            operation_info: List,
            feature_config: Dict,
            train_dataset: DataFrame,
            eval_dataset: DataFrame = None,
            test_dataset: DataFrame = None
    ):
        """
        :param operation_info: informations related to feature engineering
         include 3 part
            feature engineering method|column list to be applied
                -param of feature engineering method
        :param feature_config: key: str, value: list of feature column names
        :param train_dataset: dataframe
        :param eval_dataset: dataframe
        :param test_dataset: dataframe
        """
        self.args = args
        operation_info = [] if operation_info is None else operation_info
        self.op_name_2_info = unpack_operation_info(operation_info)

        self.feature_config = feature_config
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.test_dataset = test_dataset

    def apply(self):
        for op_name, feat_idx, params in self.op_name_2_info:
            assert op_name in NAME_2_OP, f'operation {op_name} do not exist'

            # feature_cols = self.feature_config[feat_idx]

            operation = NAME_2_OP[op_name](
                args=self.args,
                columns=self.train_dataset.columns.tolist(),
                feature_config=self.feature_config,
                feat_idx=feat_idx,
                params=params,
            )

            # fit
            operation.fit(self.train_dataset)

            if self.args.switch.save_scaler:
                operation.save(op_name)

            # transform
            self.train_dataset = operation.transformer(self.train_dataset)
            if self.eval_dataset is not None:
                self.eval_dataset = operation.transformer(self.eval_dataset)
            if self.test_dataset is not None:
                self.test_dataset = operation.transformer(self.test_dataset)

            operation.update_feature_config()  # update feature columns

        train_dataset = {
            'original_df': self.train_dataset,
            'x': self.train_dataset[self.feature_config['feature_list']].values,
            'y': self.train_dataset[self.args.task_params.label_name].values,
        }
        eval_dataset = None
        if self.eval_dataset is not None:
            eval_dataset = {
                'original_df': self.eval_dataset,
                'x': self.eval_dataset[self.feature_config['feature_list']].values,
                'y': self.eval_dataset[self.args.task_params.label_name].values,
            }
        test_dataset = None
        if self.test_dataset is not None:
            test_dataset = {
                'original_df': self.test_dataset,
                'x': self.test_dataset[self.feature_config['feature_list']].values,
                'y': self.test_dataset[self.args.task_params.label_name].values,
            }

        return train_dataset, eval_dataset, test_dataset

    def apply_with_pretrained_scaler(self, dir_):
        print(f'using pretrained scaler from {dir_}')

        for op_name, feat_idx, params in self.op_name_2_info:
            assert op_name in NAME_2_OP, f'operation {op_name} do not exist'

            if self.train_dataset is not None:
                columns = self.train_dataset.columns.tolist()
            elif self.eval_dataset is not None:
                columns = self.eval_dataset.columns.tolist()
            elif self.test_dataset is not None:
                columns = self.test_dataset.columns.tolist()

            operation = NAME_2_OP[op_name](
                args=self.args,
                columns=columns,
                feature_config=self.feature_config,
                feat_idx=feat_idx,
                params=params,
            )

            operation.load(os.path.join(dir_, op_name))

            # transform
            if self.train_dataset is not None:
                self.train_dataset = operation.transformer(self.train_dataset)
            if self.eval_dataset is not None:
                self.eval_dataset = operation.transformer(self.eval_dataset)
            if self.test_dataset is not None:
                self.test_dataset = operation.transformer(self.test_dataset)

            operation.update_feature_config()  # update feature columns

        train_dataset = None
        if self.train_dataset is not None:
            train_dataset = {
                'original_df': self.train_dataset,
                'x': self.train_dataset[self.feature_config['feature_list']].values,
                'y': self.train_dataset[self.args.task_params.label_name].values,
            }
        eval_dataset = None
        if self.eval_dataset is not None:
            eval_dataset = {
                'original_df': self.eval_dataset,
                'x': self.eval_dataset[self.feature_config['feature_list']].values,
                'y': self.eval_dataset[self.args.task_params.label_name].values,
            }
        test_dataset = None
        if self.test_dataset is not None:
            test_dataset = {
                'original_df': self.test_dataset,
                'x': self.test_dataset[self.feature_config['feature_list']].values,
                'y': self.test_dataset[self.args.task_params.label_name].values,
            }

        return train_dataset, eval_dataset, test_dataset

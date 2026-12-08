from abc import ABC, abstractmethod

from pandas import DataFrame
from torch.utils.data import DataLoader
from typing import Any, Callable, Dict, List, Optional, Tuple, Union


class BasicDataLoader(ABC):
    """
    Abstract dataloader
    """

    def __init__(self, args):
        self.args = args

    @abstractmethod
    def load_data(self, path: str) -> DataFrame:
        """
        Load data

        :param path:
        :return: DataFrame
        """
        pass

    @abstractmethod
    def preprocess(self, data: DataFrame) -> DataFrame:
        """
        Data preprocess

        :param data:
        :return: preprocessed dataframe
        """
        pass

    @abstractmethod
    def build(self, dataset: Union[Dict, DataFrame], mode: str) -> DataLoader:
        """
        Build iterable dataloader for training/prediction

        :param dataset: dataframe
        :param mode: train/eval/test
        :return: dataloader
        """


class BasicDataset(ABC):
    """
    Iterable dataset for training, tokenize text and convert it to tensor
    """

    @abstractmethod
    def _preprocess(self, inputs: Dict[str, Any]) -> Dict:
        """
        Preprocessing of single sample

        :param inputs:
        :return: dict
        """
        pass

    @abstractmethod
    def __len__(self) -> int:
        pass

    @abstractmethod
    def __getitem__(self, item: int) -> Dict:
        """
        Get single sample

        :param item:
        :return: dict of tensor
        """
        pass

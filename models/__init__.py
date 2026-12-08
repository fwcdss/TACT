from xgboost import XGBRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, Lars, BayesianRidge, SGDRegressor, HuberRegressor
from sklearn.svm import LinearSVR

# LimiX是in-context表格基座模型, 包装为sklearn风格estimator
# 重依赖(torch/limix)延迟到首次fit/predict, 无LimiX环境import也安全
from models.limix_wrapper import LimiXClassifier, LimiXRegressor

MODEL_HOST = {
    'xgbr': XGBRegressor,
    'lr': LinearRegression,
    'ridge': Ridge,
    'lasso': Lasso,
    'elastic_net': ElasticNet,
    'lars': Lars,
    'bayesian_ridge': BayesianRidge,
    'sgd_regressor': SGDRegressor,
    'huber_regressor': HuberRegressor,
    'svr': LinearSVR,
    'limix_class': LimiXClassifier,
    'limix_regressor': LimiXRegressor,
}
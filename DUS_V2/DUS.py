import numpy as np
import pandas as pd
from math import sqrt
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn import preprocessing
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
import sklearn.metrics as metrics
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.metrics import r2_score

pd.set_option('expand_frame_repr', False)
pd.set_option('display.max_rows', 5000)

X_Y_Full = pd.read_csv('test.csv')
X_Full = X_Y_Full.drop(labels='depth', axis=1)
Y_Full = X_Y_Full["depth"].copy()

X_full = np.array(X_Full)
y_full = np.array(Y_Full)
n_samples = X_full.shape[0]
n_features = X_full.shape[1]

ra = 1
result_1 = pd.DataFrame(index=np.arange(200), columns=np.arange(6))
result_2 = pd.DataFrame(index=np.arange(200), columns=np.arange(6))
result_3 = pd.DataFrame(index=np.arange(200), columns=np.arange(6))
result_4 = pd.DataFrame(index=np.arange(200), columns=np.arange(6))
while ra <= 100:
    missing_rate = 0.5
    n_missing_samples = int(np.floor(n_samples * n_features * missing_rate))
    missing_features = np.random.randint(0, n_features, n_missing_samples)
    missing_samples = np.random.randint(0, n_samples, n_missing_samples)
    X_missing = X_full.copy()
    y_missing = y_full.copy()
    X_missing[missing_samples, missing_features] = np.nan
    X_missing = pd.DataFrame(X_missing)

    X_missing_reg = X_missing.copy()
    sortindex = np.argsort(X_missing_reg.isnull().sum(axis=0)).values
    for i in sortindex:
        df = X_missing_reg
        fillc = df.iloc[:, i]
        df = pd.concat([df.iloc[:, df.columns != i], pd.DataFrame(y_full)], axis=1)
        df_0 = SimpleImputer(missing_values=np.nan, strategy='mean').fit_transform(df)
        Ytrain = fillc[fillc.notnull()]
        Ytest = fillc[fillc.isnull()]
        Xtrain = df_0[Ytrain.index, :]
        Xtest = df_0[Ytest.index, :]
        rfc = RandomForestRegressor(n_estimators=100, random_state=0)
        ### replaced by SVR(kernel="poly")/MLPRegressor(activation='relu', solver='adam', learning_rate_init=0.005, alpha=0.001, hidden_layer_sizes=(100, 50), max_iter=1000, random_state=0)
        rfc = rfc.fit(Xtrain, Ytrain)
        Ypredict_RF = rfc.predict(Xtest)
        X_missing_reg.loc[X_missing_reg.iloc[:, i].isnull(), i] = Ypredict_RF

    a=0
    r=0
    while a==0:
        X_missing_reg_0 = X_missing_reg.copy()
        X_missing_ite = np.array(X_missing_reg)
        X_missing_ite[missing_samples, missing_features] = np.nan
        X_missing_ite = pd.DataFrame(X_missing_ite)
        for i in sortindex:
            df = pd.concat([X_missing_reg.iloc[:, X_missing_reg.columns != i], pd.DataFrame(y_full)], axis=1)
            df = np.array(df)
            fillc = X_missing_ite.iloc[:, i]
            Ytrain = fillc[fillc.notnull()]
            Ytest = fillc[fillc.isnull()]
            Xtrain = df[Ytrain.index, :]
            Xtest = df[Ytest.index, :]
            rfc = RandomForestRegressor(n_estimators=100, random_state=0)
            ### replaced by SVR(kernel="poly")/MLPRegressor(activation='relu', solver='adam', learning_rate_init=0.005, alpha=0.001, hidden_layer_sizes=(100, 50), max_iter=1000, random_state=0)
            rfc = rfc.fit(Xtrain, Ytrain)
            Ypredict_RF = rfc.predict(Xtest)
            X_missing_reg.loc[X_missing_ite.iloc[:, i].isnull(), i] = Ypredict_RF
        r_squared0 = metrics.r2_score(X_missing_reg_0.loc[X_missing_ite.iloc[:, 0].isnull(), 0], X_missing_reg.loc[X_missing_ite.iloc[:, 0].isnull(), 0])
        r_squared1 = metrics.r2_score(X_missing_reg_0.loc[X_missing_ite.iloc[:, 1].isnull(), 1], X_missing_reg.loc[X_missing_ite.iloc[:, 1].isnull(), 1])
        r_squared2 = metrics.r2_score(X_missing_reg_0.loc[X_missing_ite.iloc[:, 2].isnull(), 2], X_missing_reg.loc[X_missing_ite.iloc[:, 2].isnull(), 2])
        r_squared3 = metrics.r2_score(X_missing_reg_0.loc[X_missing_ite.iloc[:, 3].isnull(), 3], X_missing_reg.loc[X_missing_ite.iloc[:, 3].isnull(), 3])
        r_squared4 = metrics.r2_score(X_missing_reg_0.loc[X_missing_ite.iloc[:, 4].isnull(), 4], X_missing_reg.loc[X_missing_ite.iloc[:, 4].isnull(), 4])
        r_squared5 = metrics.r2_score(X_missing_reg_0.loc[X_missing_ite.iloc[:, 5].isnull(), 5], X_missing_reg.loc[X_missing_ite.iloc[:, 5].isnull(), 5])
        a = 1 if r_squared0 >= 0.99 and r_squared1 >= 0.99 and r_squared2 >= 0.99 and r_squared3 >= 0.99 and r_squared4 >= 0.99 and r_squared5 >= 0.99 else 0
        r = r+1
    missing_rate = str(missing_rate)

    X_missing_reg.isnull().sum()
    result_file = pd.DataFrame(X_missing_reg)

    X_Y_Full['WC'] = result_file.iloc[:, 0]
    df_WC = X_Y_Full[['water content', 'WC']]
    df_WC = df_WC[df_WC['water content'] != df_WC['WC']]
    r_squared = metrics.r2_score(df_WC.iloc[:, 0], df_WC.iloc[:, 1])
    MSE = mean_squared_error(df_WC.iloc[:, 0], df_WC.iloc[:, 1])
    RMSE = sqrt(MSE)
    MAPE = mean_absolute_percentage_error(df_WC.iloc[:, 0], df_WC.iloc[:, 1])
    Mean_ratio = np.mean(df_WC.iloc[:, 1] / df_WC.iloc[:, 0])
    result_1.iat[ra, 0] = r_squared
    result_2.iat[ra, 0] = RMSE
    result_3.iat[ra, 0] = MAPE
    result_4.iat[ra, 0] = Mean_ratio

    X_Y_Full['DD'] = result_file.iloc[:, 1]
    df_DD = X_Y_Full[['dry density', 'DD']]
    df_DD = df_DD[df_DD['dry density'] != df_DD['DD']]
    r_squared = metrics.r2_score(df_DD.iloc[:, 0], df_DD.iloc[:, 1])
    MSE = mean_squared_error(df_DD.iloc[:, 0], df_DD.iloc[:, 1])
    RMSE = sqrt(MSE)
    MAPE = mean_absolute_percentage_error(df_DD.iloc[:, 0], df_DD.iloc[:, 1])
    Mean_ratio = np.mean(df_DD.iloc[:, 1] / df_DD.iloc[:, 0])
    result_1.iat[ra, 1] = r_squared
    result_2.iat[ra, 1] = RMSE
    result_3.iat[ra, 1] = MAPE
    result_4.iat[ra, 1] = Mean_ratio

    X_Y_Full['VR'] = result_file.iloc[:, 2]
    df_VR = X_Y_Full[['void ratio', 'VR']]
    df_VR = df_VR[df_VR['void ratio'] != df_VR['VR']]
    r_squared = metrics.r2_score(df_VR.iloc[:, 0], df_VR.iloc[:, 1])
    MSE = mean_squared_error(df_VR.iloc[:, 0], df_VR.iloc[:, 1])
    RMSE = sqrt(MSE)
    MAPE = mean_absolute_percentage_error(df_VR.iloc[:, 0], df_VR.iloc[:, 1])
    Mean_ratio = np.mean(df_VR.iloc[:, 1] / df_VR.iloc[:, 0])
    result_1.iat[ra, 2] = r_squared
    result_2.iat[ra, 2] = RMSE
    result_3.iat[ra, 2] = MAPE
    result_4.iat[ra, 2] = Mean_ratio

    X_Y_Full['LL'] = result_file.iloc[:, 3]
    df_LL = X_Y_Full[['liquid limit', 'LL']]
    df_LL = df_LL[df_LL['liquid limit'] != df_LL['LL']]
    r_squared = metrics.r2_score(df_LL.iloc[:, 0], df_LL.iloc[:, 1])
    MSE = mean_squared_error(df_LL.iloc[:, 0], df_LL.iloc[:, 1])
    RMSE = sqrt(MSE)
    MAPE = mean_absolute_percentage_error(df_LL.iloc[:, 0], df_LL.iloc[:, 1])
    Mean_ratio = np.mean(df_LL.iloc[:, 1] / df_LL.iloc[:, 0])
    result_1.iat[ra, 3] = r_squared
    result_2.iat[ra, 3] = RMSE
    result_3.iat[ra, 3] = MAPE
    result_4.iat[ra, 3] = Mean_ratio

    X_Y_Full['PL'] = result_file.iloc[:, 4]
    df_PL = X_Y_Full[['plastic limit', 'PL']]
    df_PL = df_PL[df_PL['plastic limit'] != df_PL['PL']]
    r_squared = metrics.r2_score(df_PL.iloc[:, 0], df_PL.iloc[:, 1])
    MSE = mean_squared_error(df_PL.iloc[:, 0], df_PL.iloc[:, 1])
    RMSE = sqrt(MSE)
    MAPE = mean_absolute_percentage_error(df_PL.iloc[:, 0], df_PL.iloc[:, 1])
    Mean_ratio = np.mean(df_PL.iloc[:, 1] / df_PL.iloc[:, 0])
    result_1.iat[ra, 4] = r_squared
    result_2.iat[ra, 4] = RMSE
    result_3.iat[ra, 4] = MAPE
    result_4.iat[ra, 4] = Mean_ratio

    X_Y_Full['PI'] = result_file.iloc[:, 5]
    df_PI = X_Y_Full[['plasticity index', 'PI']]
    df_PI = df_PI[df_PI['plasticity index'] != df_PI['PI']]
    r_squared = metrics.r2_score(df_PI.iloc[:, 0], df_PI.iloc[:, 1])
    MSE = mean_squared_error(df_PI.iloc[:, 0], df_PI.iloc[:, 1])
    RMSE = sqrt(MSE)
    MAPE = mean_absolute_percentage_error(df_PI.iloc[:, 0], df_PI.iloc[:, 1])
    Mean_ratio = np.mean(df_PI.iloc[:, 1] / df_PI.iloc[:, 0])
    result_1.iat[ra, 5] = r_squared
    result_2.iat[ra, 5] = RMSE
    result_3.iat[ra, 5] = MAPE
    result_4.iat[ra, 5] = Mean_ratio
    ra = ra + 1
    print(ra)

    path = 'D:/R2/' + missing_rate + '.csv'
    result_1.to_csv(path, index=True, encoding='gbk')
    path = 'D:/RMSE/' + missing_rate + '.csv'
    result_2.to_csv(path, index=True, encoding='gbk')
    path = 'D:/MAPE/' + missing_rate + '.csv'
    result_3.to_csv(path, index=True, encoding='gbk')
    path = 'D:/Mean_ratio/' + missing_rate + '.csv'
    result_4.to_csv(path, index=True, encoding='gbk')

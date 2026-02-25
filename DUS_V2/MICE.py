
import pandas as pd
import numpy as np
import sklearn.metrics as metrics
from sklearn.metrics import mean_squared_error
from math import sqrt
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.preprocessing import MinMaxScaler
mm = MinMaxScaler()
from fancyimpute import IterativeImputer
from sklearn.linear_model import LinearRegression

result_1 = pd.DataFrame(index=np.arange(200), columns=np.arange(6))
result_2 = pd.DataFrame(index=np.arange(200), columns=np.arange(6))
result_3 = pd.DataFrame(index=np.arange(200), columns=np.arange(6))
result_4 = pd.DataFrame(index=np.arange(200), columns=np.arange(6))

data_1 = pd.read_csv('test.csv')
stand = mm.fit_transform(data_1)

ra = 1
missing_rate = 0.5
while ra <= 100:
    ra = str(ra)
    missing_rate = str(missing_rate)

    path = 'D:MD100C' + missing_rate + ra + '.csv'
    input = pd.read_csv(path, index_col=0, encoding='gb18030')
    input = mm.inverse_transform(input)
    input = pd.DataFrame(input)
    imputer = IterativeImputer(estimator=LinearRegression(), max_iter=100, random_state=0)
    data_imputed = imputer.fit_transform(input)
    output = pd.DataFrame(data_imputed, columns=data.columns)
    output = pd.DataFrame(output)
    output.columns = ['0', '1', '2', '3', '4', '5', '6']
    ra = int(ra)
    output0 = output.loc[input.iloc[:, 0].isnull(), '0']
    data0 = data_1.loc[input.iloc[:, 0].isnull(), 'water content']
    r_squared = metrics.r2_score(data0, output0)
    MSE = mean_squared_error(data0, output0)
    RMSE = sqrt(MSE)
    MAPE = mean_absolute_percentage_error(data0, output0)
    Mean_ratio = np.mean(output0 / data0)
    result_1.iat[ra, 0] = r_squared
    result_2.iat[ra, 0] = RMSE
    result_3.iat[ra, 0] = MAPE
    result_4.iat[ra, 0] = Mean_ratio


    output1 = output.loc[input.iloc[:, 1].isnull(), '1']
    data1 = data_1.loc[input.iloc[:, 1].isnull(), 'dry density']
    r_squared = metrics.r2_score(data1, output1)
    MSE = mean_squared_error(data1, output1)
    RMSE = sqrt(MSE)
    MAPE = mean_absolute_percentage_error(data1, output1)
    Mean_ratio = np.mean(output1 / data1)
    result_1.iat[ra, 1] = r_squared
    result_2.iat[ra, 1] = RMSE
    result_3.iat[ra, 1] = MAPE
    result_4.iat[ra, 1] = Mean_ratio

    output2 = output.loc[input.iloc[:, 2].isnull(), '2']
    data2 = data_1.loc[input.iloc[:, 2].isnull(), 'void ratio']
    r_squared = metrics.r2_score(data2, output2)

    MSE = mean_squared_error(data2, output2)
    RMSE = sqrt(MSE)
    MAPE = mean_absolute_percentage_error(data2, output2)
    Mean_ratio = np.mean(output2 / data2)
    result_1.iat[ra, 2] = r_squared
    result_2.iat[ra, 2] = RMSE
    result_3.iat[ra, 2] = MAPE
    result_4.iat[ra, 2] = Mean_ratio


    output3 = output.loc[input.iloc[:, 3].isnull(), '3']
    data3 = data_1.loc[input.iloc[:, 3].isnull(), 'liquid limit']
    r_squared = metrics.r2_score(data3, output3)
    MSE = mean_squared_error(data3, output3)
    RMSE = sqrt(MSE)
    MAPE = mean_absolute_percentage_error(data3, output3)
    Mean_ratio = np.mean(output3 / data3)
    result_1.iat[ra, 3] = r_squared
    result_2.iat[ra, 3] = RMSE
    result_3.iat[ra, 3] = MAPE
    result_4.iat[ra, 3] = Mean_ratio

    output4 = output.loc[input.iloc[:, 4].isnull(), '4']
    data4 = data_1.loc[input.iloc[:, 4].isnull(), 'plastic limit']
    r_squared = metrics.r2_score(data4, output4)
    MSE = mean_squared_error(data4, output4)
    RMSE = sqrt(MSE)
    MAPE = mean_absolute_percentage_error(data4, output4)
    Mean_ratio = np.mean(output4 / data4)
    result_1.iat[ra, 4] = r_squared
    result_2.iat[ra, 4] = RMSE
    result_3.iat[ra, 4] = MAPE
    result_4.iat[ra, 4] = Mean_ratio


    output5 = output.loc[input.iloc[:, 5].isnull(), '5']
    data5 = data_1.loc[input.iloc[:, 5].isnull(), 'plasticity index']
    r_squared = metrics.r2_score(data5, output5)
    MSE = mean_squared_error(data5, output5)
    RMSE = sqrt(MSE)
    MAPE = mean_absolute_percentage_error(data5, output5)
    Mean_ratio = np.mean(output5 / data5)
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
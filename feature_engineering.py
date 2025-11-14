import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#binning balance-estimated salary


def feature_engineer(input_path, output_path):

    df = pd.read_csv(input_path)

    df['Age_Balance'] = df['Age'] * df['Balance']
    df['Age_Active'] = df['Age'] * df['IsActiveMember']
    df['Credit_Geo_Ger'] = df['CreditScore'] * df['Geography_Germany']
    df['Credit_Geo_Fra'] = df['CreditScore'] * df['Geography_France']
    df['Credit__Geo_Spa'] = df['CreditScore'] * df['Geography_Spain']
    df['Balance_to_Salary'] = df['Balance'] / (df['EstimatedSalary'] + 1)

    # df["Ch'iu"] = (df['Surname']=="Ch'iu").astype(int)
    # df["Ch'ang"] = (df['Surname']=="Ch'ang").astype(int)
    # df["Ch'ien"] = (df['Surname']=="Ch'ien").astype(int)
    # df["T'ien"] = (df['Surname']=="T'ien").astype(int)
    # df["Hsia"] = (df['Surname']=="Hsia").astype(int)
    # df["Maclean"] = (df['Surname']=="Maclean").astype(int)
    # df["Ch'eng"] = (df['Surname']=="Ch'eng").astype(int)
    # df["Kao"] = (df['Surname']=="Kao").astype(int)
    # df["Hsueh"] = (df['Surname']=="Hsueh").astype(int)
    # df["Hs?"] = (df['Surname']=="Hs?").astype(int)

    # df = df.drop(columns=["Geography2"])

    df['Products_per_Year'] = df['NumOfProducts'] / (df['Tenure'] + 1)
    df['Card_Activity'] = df['HasCrCard'] * df['IsActiveMember']
    df['Log_Balance'] = np.log1p(df['Balance'])
    df['Log_Salary'] = np.log1p(df['EstimatedSalary'])
    df['Balance_standartnormal'] = (df['Balance'] - df['Balance'].mean()) / df['Balance'].std()
    df['Log_Balance'] = np.log1p(df['Balance'])
    df['Log_Salary'] = np.log1p(df['EstimatedSalary'])

    df['Age_Bin'] = pd.cut(df['Age'], bins=[18, 30, 40, 50, 60, 100], labels=False)


    df = df.drop(columns=['CustomerId', 'Balance', 'Age', 'EstimatedSalary', 'IsActiveMember','Geography_France','Geography_Germany','Geography_Spain'])
    df.to_csv(output_path, index=False)

feature_engineer('train2.csv','train3.csv')
feature_engineer('test2.csv','test2.csv')
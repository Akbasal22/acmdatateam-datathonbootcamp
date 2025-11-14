import pandas as pd


def preprocess(path1, path2):
    df = pd.read_csv(path1)

    x = df['Surname'].value_counts().sort_values(ascending=False).head(10)
    y = df['Surname'].nunique()

    # print(x)
    # print(y)

    # One-hot encode categorical columns, keeping all other columns intact
    df = pd.get_dummies(df, columns=['Geography', 'Gender'], drop_first=False)


    df.to_csv(path2, index=False)

preprocess('test.csv', 'test2.csv')
preprocess('train.csv', 'train2.csv')


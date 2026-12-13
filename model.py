import pandas as pd 
from sklearn.model_selection import train_test_split

df = pd.read_csv('urbandata_cleaned.csv')
print('Data Shape -',df.shape)

X = df.drop(columns=['failure, 'inspector_id'], errors='ignore')
Y = df['failure'].astype(int)




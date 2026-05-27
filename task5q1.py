import seaborn as sb
import pandas as pd
import numpy as np

df = sb.load_dataset('titanic')

print(df.columns)

df1 = df[(df['who'] != 'child') & (df['fare'] > 30)]
print(df1)

sibsp = df['sibsp'].to_numpy()
parch = df['parch'].to_numpy()
df['Family Size'] = sibsp + parch + 1
print("Family size: ")
print(df['Family Size'])

fare = df['fare'].to_numpy()
fam_size = df['Family Size'].to_numpy()
df['Fare per person'] = fare/fam_size
print("Fare per person: ")
print(df['Fare per person'])

print("Average fare: ")
print(df.groupby(['pclass' , 'sex'])['fare'].mean().round(3))

print("Survival Rate: ")
print(df.groupby(['pclass' , 'sex'])['survived'].mean().round(3))



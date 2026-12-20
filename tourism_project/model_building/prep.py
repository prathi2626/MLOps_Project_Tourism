import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("tourism_project/data/tourism_clean.csv")
df.drop(columns=["Unnamed: 0", "CustomerID"], inplace=True, errors="ignore")

X = df.drop(columns=["ProdTaken"])
y = df["ProdTaken"]

# stratify=y keeps the purchase ratio consistent across splits
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print("Data prepared: train/test splits written.")
print("Type values kept as:", sorted(X["TypeofContact"].unique()))

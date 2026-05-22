import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from preprocess import load_and_clean_data

df = load_and_clean_data()

df = pd.get_dummies(df, columns=['location'])

X = df.drop(['price', 'size'], axis=1)
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

score = model.score(X_test, y_test)
print("Model Accuracy:", score)

joblib.dump(model, "models/house_model.pkl")
joblib.dump(X.columns.tolist(), "models/columns.pkl")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error,r2_score

data={
    'Hours':[1,1.5,2,2.5,3,3.5,4,4.5,5],
    'Scores':[35,40,45,50,55,60,65,70,75]
}
df=pd.DataFrame(data)

print("Dataset")
print(df)

plt.scatter(df['Hours'],df['Scores'])
plt.xlabel("Hours of Study")
plt.ylabel("Scores")
plt.title("Hours of Study vs Scores")
plt.show()

#split the data into features and target
X = df[['Hours']]
y=df['Scores']
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=0)

model = LinearRegression()
model.fit(X_train,y_train)

print("\n Model Regression")
print("Slope(m): ",model.coef_[0])
print("Intecept(c): ",model.intercept_)

#make predictions (New Data)
new_hours = np.array([[6],[7],[8]])
predicted_scores = model.predict(new_hours)

print("\n Predictions:")
for h,s in zip(new_hours,predicted_scores):
  print(f"Hours: {h[0]} -> Predicted Scores = {s:.2f}")
plt.scatter(X,y)
plt.plot(X,y)
plt.scatter(new_hours, predicted_scores)
plt.xlabel("Hours")
plt.ylabel("Scores")
plt.title("Prediction using simple Linear Regression")
plt.show()


y_test_pred = model.predict(X_test)

mse = mean_squared_error(y_test,y_test_pred)
rmse  = np.sqrt(mse)
r2 = r2_score(y_test,y_test_pred)

print("\nModel Evaluation")
print("Mean Squared Error (mse):",mse)
print("Root Mean Squared Error (rmse):",rmse)
print("R Squared Error:",r2)
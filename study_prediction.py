# 1. Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
# 2. Read dataset
df = pd.read_csv("linear.csv")
print("Student Dataset:")
print(df)
# 3. Separate input and output
X = df[["Study hours"]]
y = df["Marks"]
# 4. Create Linear Regression model
model = LinearRegression()
# 5. Train the model
model.fit(X, y)
# 6. Find slope and intercept
print("\nSlope:", model.coef_[0])
print("Intercept:", model.intercept_)
# 7. Predict marks for new study hours
hours = float(input("\nEnter study hours: "))
new_data = pd.DataFrame({
    "Study hours": [hours]
})
predicted_marks = model.predict(new_data)
print("Predicted Marks:", predicted_marks[0])
# 8. Visualize the data
plt.scatter(X, y, label="Actual Marks")
plt.plot(
    X,
    model.predict(X),
    color="red",
    label="Regression Line"
)
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Study Hours vs Marks")
plt.legend()
plt.show()

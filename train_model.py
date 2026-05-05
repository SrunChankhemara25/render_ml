import pickle
from sklearn.ensemble import RandomForestClassifier
import numpy as np

# Fake training data
# [study_hours, attendance_percent, previous_score]
X = [
    [1, 40, 30], [2, 50, 40], [1, 30, 25], [2, 45, 35],
    [1, 55, 45], [3, 60, 50], [4, 65, 55], [3, 70, 60],
    [5, 75, 65], [6, 80, 70], [7, 85, 75], [8, 90, 80],
    [9, 92, 85], [10, 95, 90], [8, 88, 82], [7, 83, 78],
    [6, 78, 72], [5, 72, 68], [4, 68, 62], [9, 95, 88],
]

# 0 = Fail, 1 = Pass
y = [0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,0,1]

model = RandomForestClassifier()
model.fit(X, y)

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved as model.pkl")
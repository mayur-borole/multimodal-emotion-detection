import pickle

# Replace this with your actual trained fusion model variable
# For example, if your fusion model is already trained in another script,
# import it here. If not, you can temporarily create a dummy model:

from sklearn.ensemble import RandomForestClassifier
import numpy as np

# Dummy training data (replace with your actual model and data)
X_train = np.random.rand(10, 3)
y_train = np.random.randint(0, 2, size=(10,))
fusion_model = RandomForestClassifier()
fusion_model.fit(X_train, y_train)

# Save the trained model
with open("fusion_model.pkl", "wb") as f:
    pickle.dump(fusion_model, f)

print("fusion_model.pkl created successfully!")

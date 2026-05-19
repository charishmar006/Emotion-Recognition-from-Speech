import librosa
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Example emotions
emotions = ['happy', 'sad', 'angry', 'neutral']

# Dummy audio feature data
X = np.random.rand(100, 40)

# Labels
y = np.random.choice(emotions, 100)

# Split data
x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2
)

# Create model
model = MLPClassifier(hidden_layer_sizes=(100,),
                      max_iter=500)

# Train model
model.fit(x_train, y_train)

# Predict
prediction = model.predict(x_test)

# Accuracy
accuracy = accuracy_score(y_test, prediction)

print("Emotion Recognition Accuracy:", accuracy)

# Test prediction
sample = np.random.rand(1, 40)

result = model.predict(sample)

print("Predicted Emotion:", result[0])
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Dataset Path
BASE_PATH = r"DOG VS CAT\dogs-vs-cats-classification\train"

CAT_PATH = os.path.join(BASE_PATH, "cats")
DOG_PATH = os.path.join(BASE_PATH, "dogs")

images = []
labels = []

print("Loading Cat Images...")

for file in os.listdir(CAT_PATH)[:500]:
    img = cv2.imread(os.path.join(CAT_PATH, file))

    if img is None:
        continue

    img = cv2.resize(img, (32, 32))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    images.append(img.flatten())
    labels.append(0)

print("Loading Dog Images...")

for file in os.listdir(DOG_PATH)[:500]:
    img = cv2.imread(os.path.join(DOG_PATH, file))

    if img is None:
        continue

    img = cv2.resize(img, (32, 32))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    images.append(img.flatten())
    labels.append(1)

X = np.array(images)
y = np.array(labels)

print(f"\nTotal Images Loaded: {len(X)}")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("Training SVM Model...")

model = SVC(kernel="linear", C=1.0)

model.fit(X_train, y_train)

print("Training Completed!")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 40)
print(f"Accuracy: {accuracy * 100:.2f}%")
print("=" * 40)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Cat", "Dog"]
)

disp.plot()
plt.title("Confusion Matrix")
plt.show()

# Predict New Image
test_image_path = input("\nEnter Image Path: ")

img = cv2.imread(test_image_path)

if img is None:
    print("Image not found!")

else:
    original = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img = cv2.resize(img, (32, 32))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    img = img.flatten().reshape(1, -1)

    img = scaler.transform(img)

    prediction = model.predict(img)

    label = "CAT 🐱" if prediction[0] == 0 else "DOG 🐶"

    plt.figure(figsize=(6, 6))
plt.imshow(original)
plt.title(f"Prediction: {label}", fontsize=14)
plt.axis("off")
plt.savefig("prediction_result.png", bbox_inches="tight")

plt.show()
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# 1. Load dataset
iris = load_iris()
data = iris.data # features: sepal length, sepal width, petal length, petal width
targets = iris.target # Target: species (0,1,2) # labels: Setosa, Versicolor, Virginica

# 2. Split to train/test (80% training, 20% testing)
data_train, data_test, targets_train, targets_test = train_test_split(
    data,
    targets,
    test_size=0.2,
    random_state=42
)

# 3. Create and train the model

# (KNN classifier)
classifier_model = KNeighborsClassifier(n_neighbors=3)
classifier_model.fit(data_train, targets_train)

# (SVC Linear)
support_vector_model = SVC(kernel='linear')
support_vector_model.fit(data_train, targets_train)

# 4. Predict
classifier_pred = classifier_model.predict(data_test)
support_vector_pred = support_vector_model.predict(data_test)

# 5. Accuracy
linear_accuracy = accuracy_score(targets_test, support_vector_pred)
classifier_accuracy = accuracy_score(targets_test, classifier_pred)
print("Linear Support Vector Accuracy:", round(linear_accuracy * 100, 2), "%")
print("Classifier Accuracy:", round(classifier_accuracy * 100, 2), "%")




# LR_2_task_5.py
# Завдання 2.5. Класифiкацiя даних лiнiйним класифiкатором Ridge
# Виконав: студент 4 курсу, гр. 404, Швиндiн Єгор

import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import RidgeClassifier
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.metrics import confusion_matrix
from io import BytesIO
import seaborn as sns
import matplotlib.pyplot as plt

sns.set()

# Завантаження датасету
iris = load_iris()
X, y = iris.data, iris.target

# Подiл на навчальну та тестову вибiрки
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.3, random_state=0)

# Створення i навчання Ridge-класифiкатора
clf = RidgeClassifier(tol=1e-2, solver="sag")
clf.fit(Xtrain, ytrain)
ypred = clf.predict(Xtest)

# Показники якостi
print('Accuracy:        ', np.round(metrics.accuracy_score(ytest, ypred), 4))
print('Precision:       ', np.round(metrics.precision_score(ytest, ypred, average='weighted'), 4))
print('Recall:          ', np.round(metrics.recall_score(ytest, ypred, average='weighted'), 4))
print('F1 Score:        ', np.round(metrics.f1_score(ytest, ypred, average='weighted'), 4))
print('Cohen Kappa:     ', np.round(metrics.cohen_kappa_score(ytest, ypred), 4))
print('Matthews Corrcoef:', np.round(metrics.matthews_corrcoef(ytest, ypred), 4))
print('\n\t\tClassification Report:\n', metrics.classification_report(ypred, ytest))

# Матриця плутанини (confusion matrix)
mat = confusion_matrix(ytest, ypred)
plt.figure(figsize=(6, 5))
sns.heatmap(mat.T, square=True, annot=True, fmt='d', cbar=False,
            xticklabels=iris.target_names, yticklabels=iris.target_names)
plt.xlabel('true label')
plt.ylabel('predicted label')
plt.title('Confusion matrix (Ridge classifier, Iris)')
plt.savefig("../figures/Confusion.jpg", dpi=120, bbox_inches='tight')

# Збереження ще й у SVG (як вимагає методичка)
f = BytesIO()
plt.savefig(f, format="svg")
plt.close()
print("\nЗображення Confusion.jpg збережено.")

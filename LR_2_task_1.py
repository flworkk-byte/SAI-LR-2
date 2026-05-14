# LR_2_task_1.py
# Завдання 2.1. Класифiкацiя за допомогою машини опорних векторiв (SVM)
# Виконав: студент 4 курсу, гр. 404, Швиндiн Єгор

import numpy as np
from sklearn import preprocessing
from sklearn.svm import LinearSVC
from sklearn.multiclass import OneVsOneClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Вхiдний файл, який мiстить данi
input_file = 'income_data.txt'

# Читання даних
X = []
y = []
count_class1 = 0
count_class2 = 0
max_datapoints = 25000

with open(input_file, 'r') as f:
    for line in f.readlines():
        if count_class1 >= max_datapoints and count_class2 >= max_datapoints:
            break

        if '?' in line:
            continue

        data = line[:-1].split(', ')

        if data[-1] == '<=50K' and count_class1 < max_datapoints:
            X.append(data)
            count_class1 += 1

        if data[-1] == '>50K' and count_class2 < max_datapoints:
            X.append(data)
            count_class2 += 1

# Перетворення на масив numpy
X = np.array(X)

# Перетворення рядкових даних на числовi
label_encoder = []
X_encoded = np.empty(X.shape)
for i, item in enumerate(X[0]):
    if item.isdigit():
        X_encoded[:, i] = X[:, i]
    else:
        label_encoder.append(preprocessing.LabelEncoder())
        X_encoded[:, i] = label_encoder[-1].fit_transform(X[:, i])

X = X_encoded[:, :-1].astype(int)
y = X_encoded[:, -1].astype(int)

# Подiл на навчальну та тестову вибiрки 80/20
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=5)

# Створення та навчання SVM-класифiкатора з лiнiйним ядром
classifier = OneVsOneClassifier(LinearSVC(random_state=0, max_iter=5000))
classifier.fit(X_train, y_train)

# Прогноз на тестовiй вибiрцi
y_test_pred = classifier.predict(X_test)

# Обчислення показникiв якостi
accuracy = accuracy_score(y_test, y_test_pred)
precision = precision_score(y_test, y_test_pred, average='weighted')
recall = recall_score(y_test, y_test_pred, average='weighted')
f1 = f1_score(y_test, y_test_pred, average='weighted')

# F-мiра через крос-валiдацiю
f1_cv = cross_val_score(classifier, X, y, scoring='f1_weighted', cv=3)

print("=== SVM з лiнiйним ядром ===")
print("Accuracy:  " + str(round(100 * accuracy, 2)) + "%")
print("Precision: " + str(round(100 * precision, 2)) + "%")
print("Recall:    " + str(round(100 * recall, 2)) + "%")
print("F1 score:  " + str(round(100 * f1, 2)) + "%")
print("F1 (cross-validation, cv=3): " + str(round(100 * f1_cv.mean(), 2)) + "%")

# Прогноз для тестової точки
input_data = ['37', 'Private', '215646', 'HS-grad', '9', 'Never-married',
              'Handlers-cleaners', 'Not-in-family', 'White', 'Male',
              '0', '0', '40', 'United-States']

# Кодування тестової точки даних
input_data_encoded = [-1] * len(input_data)
count = 0
for i, item in enumerate(input_data):
    if item.isdigit():
        input_data_encoded[i] = int(input_data[i])
    else:
        input_data_encoded[i] = int(label_encoder[count].transform([input_data[i]])[0])
        count += 1

input_data_encoded = np.array(input_data_encoded).reshape(1, -1)

# Передбачення
predicted_class = classifier.predict(input_data_encoded)
print("\nТестова точка: " + str(input_data))
print("Прогноз класу: " + label_encoder[-1].inverse_transform(predicted_class)[0])

# LR_2_task_4.py
# Завдання 2.4. Порiвняння якостi класифiкаторiв для набору даних income_data
# Виконав: студент 4 курсу, гр. 404, Швиндiн Єгор

import numpy as np
from sklearn import preprocessing
from matplotlib import pyplot
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC


# Завантаження та пiдготовка даних
input_file = 'income_data.txt'

X = []
count_class1 = 0
count_class2 = 0
max_datapoints = 5000  # обмеження для пришвидшення розрахункiв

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

X = np.array(X)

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

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=1)


# Список алгоритмiв
models = []
models.append(('LR', LogisticRegression(solver='lbfgs', max_iter=1000)))
models.append(('LDA', LinearDiscriminantAnalysis()))
models.append(('KNN', KNeighborsClassifier()))
models.append(('CART', DecisionTreeClassifier(random_state=1)))
models.append(('NB', GaussianNB()))
models.append(('SVM', SVC(gamma='auto')))

# Оцiнка через крос-валiдацiю
results = []
names = []
print("--- Оцiнка алгоритмiв через 10-кратну крос-валiдацiю ---")
for name, model in models:
    kfold = StratifiedKFold(n_splits=10, random_state=1, shuffle=True)
    cv_results = cross_val_score(model, X_train, y_train, cv=kfold, scoring='accuracy')
    results.append(cv_results)
    names.append(name)
    print('%s: %f (%f)' % (name, cv_results.mean(), cv_results.std()))

# Дiаграма розмаху для порiвняння
pyplot.figure(figsize=(8, 5))
pyplot.boxplot(results, labels=names)
pyplot.title('Algorithm Comparison (income_data)')
pyplot.ylabel('Accuracy')
pyplot.savefig('../figures/income_algo_comparison.png', dpi=120, bbox_inches='tight')
pyplot.close()


# Детальна оцiнка найкращого алгоритму на тестi
print("\n--- Детальна оцiнка кожного алгоритму на тестовiй вибiрцi ---")
best_name = None
best_acc = -1
for name, model in models:
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"\n{name}: Accuracy = {acc:.4f}")
    if acc > best_acc:
        best_acc = acc
        best_name = name

print(f"\n=> Найкращий алгоритм за accuracy на тестi: {best_name} ({best_acc:.4f})")

# Деталiзацiя для найкращого
best_model = dict(models)[best_name]
best_model.fit(X_train, y_train)
preds = best_model.predict(X_test)
print(f"\nМатриця помилок для {best_name}:")
print(confusion_matrix(y_test, preds))
print(f"\nЗвiт про класифiкацiю для {best_name}:")
print(classification_report(y_test, preds, target_names=['<=50K', '>50K']))

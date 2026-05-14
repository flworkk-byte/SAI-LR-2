# LR_2_task_3.py
# Завдання 2.3. Порiвняння якостi класифiкаторiв на прикладi класифiкацiї iрисiв
# Виконав: студент 4 курсу, гр. 404, Швиндiн Єгор

import numpy as np
from sklearn.datasets import load_iris
from pandas import read_csv
from pandas.plotting import scatter_matrix
from matplotlib import pyplot
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC


# КРОК 1. ЗАВАНТАЖЕННЯ ТА ВИВЧЕННЯ ДАНИХ

# Завантаження через sklearn (для ознайомлення зi структурою)
iris_dataset = load_iris()
print("Ключi iris_dataset:\n{}".format(iris_dataset.keys()))
print("\nОпис набору (фрагмент):")
print(iris_dataset['DESCR'][:193] + "\n...")
print("\nНазви вiдповiдей: {}".format(iris_dataset['target_names']))
print("Назви ознак: {}".format(iris_dataset['feature_names']))
print("Тип масиву data: {}".format(type(iris_dataset['data'])))
print("Форма масиву data: {}".format(iris_dataset['data'].shape))
print("Перших п'ять прикладiв:")
print(iris_dataset['data'][:5])
print("Вiдповiдi: {}".format(iris_dataset['target']))


# Завантаження через pandas. Можна використати URL або локальний файл.
# url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/iris.csv"
url = "iris.csv"
names = ['sepal-length', 'sepal-width', 'petal-length', 'petal-width', 'class']
dataset = read_csv(url, names=names)

print("\n--- Дослiдження датасету ---")
print("Розмiрнiсть (shape):", dataset.shape)
print("\nПершi 20 рядкiв:")
print(dataset.head(20))
print("\nСтатистичне зведення:")
print(dataset.describe())
print("\nРозподiл за класами:")
print(dataset.groupby('class').size())


# КРОК 2. ВIЗУАЛIЗАЦIЯ ДАНИХ

# Дiаграма розмаху
dataset.plot(kind='box', subplots=True, layout=(2, 2), sharex=False, sharey=False)
pyplot.suptitle('Дiаграма розмаху атрибутiв')
pyplot.savefig('../figures/iris_boxplot.png', dpi=120, bbox_inches='tight')
pyplot.close()

# Гiстограма
dataset.hist()
pyplot.suptitle('Гiстограма розподiлу атрибутiв')
pyplot.savefig('../figures/iris_hist.png', dpi=120, bbox_inches='tight')
pyplot.close()

# Матриця дiаграм розсiювання
scatter_matrix(dataset)
pyplot.suptitle('Матриця дiаграм розсiювання')
pyplot.savefig('../figures/iris_scatter_matrix.png', dpi=120, bbox_inches='tight')
pyplot.close()


# КРОК 3. СТВОРЕННЯ НАВЧАЛЬНОГО ТА ТЕСТОВОГО НАБОРIВ

array = dataset.values
X = array[:, 0:4]
y = array[:, 4]

X_train, X_validation, Y_train, Y_validation = train_test_split(
    X, y, test_size=0.20, random_state=1)


# КРОК 4. ПОБУДОВА МОДЕЛЕЙ

models = []
models.append(('LR', LogisticRegression(solver='lbfgs', max_iter=1000)))
models.append(('LDA', LinearDiscriminantAnalysis()))
models.append(('KNN', KNeighborsClassifier()))
models.append(('CART', DecisionTreeClassifier()))
models.append(('NB', GaussianNB()))
models.append(('SVM', SVC(gamma='auto')))

results = []
names = []
print("\n--- Оцiнка алгоритмiв через 10-кратну крос-валiдацiю ---")
for name, model in models:
    kfold = StratifiedKFold(n_splits=10, random_state=1, shuffle=True)
    cv_results = cross_val_score(model, X_train, Y_train, cv=kfold, scoring='accuracy')
    results.append(cv_results)
    names.append(name)
    print('%s: %f (%f)' % (name, cv_results.mean(), cv_results.std()))

# Дiаграма розмаху для порiвняння
pyplot.figure(figsize=(8, 5))
pyplot.boxplot(results, labels=names)
pyplot.title('Algorithm Comparison')
pyplot.ylabel('Accuracy')
pyplot.savefig('../figures/iris_algo_comparison.png', dpi=120, bbox_inches='tight')
pyplot.close()


# КРОК 6-7. ПРОГНОЗ I ОЦIНКА ЯКОСТI НА КОНТРОЛЬНIЙ ВИБIРЦI

model = SVC(gamma='auto')
model.fit(X_train, Y_train)
predictions = model.predict(X_validation)

print("\n--- Оцiнка моделi SVM на контрольнiй вибiрцi ---")
print("Accuracy: ", accuracy_score(Y_validation, predictions))
print("\nМатриця помилок:")
print(confusion_matrix(Y_validation, predictions))
print("\nЗвiт про класифiкацiю:")
print(classification_report(Y_validation, predictions))


# КРОК 8. ПРОГНОЗ ДЛЯ НОВОЇ КВIТКИ

X_new = np.array([[5, 2.9, 1, 0.2]])
print("Форма масиву X_new: {}".format(X_new.shape))

prediction = model.predict(X_new)
print("Прогноз: {}".format(prediction))
print("Спрогнозована мiтка (сорт): {}".format(prediction[0]))

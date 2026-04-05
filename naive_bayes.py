import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split 
from sklearn.naive_bayes import MultinomialNB
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, accuracy_score

heart = pd.read_csv("heart_dummy_300_rows.csv")
print(heart.head())

sns.histplot(heart["age"], color="red")
plt.show()

print(heart.shape)

print(heart[heart["age"]=="30"])
print(heart.describe())

print(heart["sex"].value_counts())
plt.bar(list(("Male", "Female")), list(heart["sex"].value_counts().values))
plt.show() 

print(heart["cp"].value_counts())

plt.bar(list(("level-0", "level-1", "level-2", "level-3")), list(heart["cp"].value_counts()))
plt.show()

sns.histplot(heart['chol'])
plt.show()

print(heart["target"].value_counts())
plt.bar(list(("safe", "not safe")), list(heart["target"].value_counts()) )
plt.show()

y = heart[["target"]]
x = heart[["age"]]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3)

model = MultinomialNB()

model.fit(x_train, y_train)
y_pred = model.predict(x_test)
print(y_test.head())
print(y_pred[0:5]) 

print(confusion_matrix( y_test, y_pred))
print((47)/(43+47))


x1= heart[["age", "trestbps", "chol"]]
y1= heart[["target"]]

x_train1, x_test1, y_train1, y_test1 = train_test_split(x, y, test_size=0.3)
model1 = GaussianNB()
model1.fit(x_train1, y_train1)
y_pred1 = model1.predict(x_test1)

print(y_test1.head())
print(y_pred1[0:5])

print(confusion_matrix( y_test, y_pred))
print(accuracy_score( y_test, y_pred))
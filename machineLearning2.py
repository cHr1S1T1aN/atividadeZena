from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

iris= load_iris()
x = iris.data
y = iris.target

x_treino,x_teste,y_treino,y_teste= train_test_split(x,y,test_size=0.3,random_state=42)

modelo=KNeighborsClassifier(n_neighbors=3)

modelo.fit(x_treino,y_treino)

y_pred = modelo.predict(x_teste)

acuracia = accuracy_score(y_teste,y_pred)

print(f"Acuracuia do modelo: {acuracia*100:.2f}%")

novo_exemplo = [[2.0,3.5,9.5,0.2]]

classe_prevista = modelo.predict(novo_exemplo)
print(f"Classe prevista para a nova flor: {iris.target_names[classe_prevista][0]}")

print("🚀 Iniciando o script...")
from sklearn.linear_model import LinearRegression
import numpy as np

# Corrigido: x como array 2D
x = np.array([[1], [2], [3], [4], [5]])
y = np.array([5, 6, 7, 8, 9])

modelo = LinearRegression()
modelo.fit(x, y)

# Também precisa ser 2D para previsão
horas_estudo = np.array([[6]])
previsao = modelo.predict(horas_estudo)

print(f"Se o aluno estudar 6 horas, a nota prevista é: {previsao[0]:.2f}")
print("✅ Script finalizado com sucesso!")
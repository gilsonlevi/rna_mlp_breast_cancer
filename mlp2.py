# ==========================================================
# MLP - DIAGNÓSTICO DE CÂNCER DE MAMA (Breast Cancer Wisconsin)
# Versão com scikit-learn (não precisa de TensorFlow)
# Fluxo: dados -> redução 30->20 variáveis -> divisão -> normalização
#        -> arquitetura -> treinamento -> avaliação no teste
# Requer repositorio.py na mesma pasta (define X e y).
# ==========================================================
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay, accuracy_score,
                             precision_score, recall_score, f1_score, fbeta_score, log_loss)

from repositorio import X, y

SEED = 42
np.random.seed(SEED)

# ==========================================================
# 1) REDUÇÃO DE VARIÁVEIS (30 -> 20) POR CORRELAÇÃO
#    Remove uma variável de cada par com |correlação de Pearson| > 0.90
# ==========================================================
limite = 0.90
corr = X.corr()
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
colunas_remover = [c for c in upper.columns if any(abs(upper[c]) > limite)]
X_reduzido = X.drop(columns=colunas_remover)

print("Dimensão original :", X.shape)
print("Dimensão reduzida :", X_reduzido.shape)

# Alvo: M (maligno) = 1, B (benigno) = 0
y = (y.iloc[:, 0] == "M").astype(int)

# ==========================================================
# 2) DIVISÃO ESTRATIFICADA: 70% treino / 15% validação / 15% teste
#    (feita ANTES da normalização, para evitar data leakage)
# ==========================================================
X_temp, X_test, y_temp, y_test = train_test_split(
    X_reduzido, y, test_size=0.15, stratify=y, random_state=SEED)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.1765, stratify=y_temp, random_state=SEED)

for nome, yy in [("Treino", y_train), ("Validação", y_val), ("Teste", y_test)]:
    print(f"{nome:10s}: {len(yy):3d} amostras | % maligno = {yy.mean():.2%}")

# ==========================================================
# 3) NORMALIZAÇÃO (Min-Max): Xnorm = (X - Xmin) / (Xmax - Xmin)
#    fit apenas no treino; transform nos três conjuntos
# ==========================================================
scaler = MinMaxScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

# ==========================================================
# 4) ARQUITETURA: Entrada (20) -> Densa (16, ReLU) -> Densa (8, ReLU) -> Saída (1, Sigmoid)
#    No MLPClassifier binário, a saída já é sigmoid e a perda é Binary Cross-Entropy.
# ==========================================================
modelo = MLPClassifier(
    hidden_layer_sizes=(16, 8),   # duas camadas ocultas
    activation="relu",            # ativação das camadas ocultas
    solver="adam",                # otimizador
    learning_rate_init=0.001,     # taxa de aprendizado
    batch_size=32,                # tamanho do lote
    alpha=0.0,                    # sem regularização L2 (modelo base)
    random_state=SEED,
)

# ==========================================================
# 5) TREINAMENTO (com Early Stopping manual usando o conjunto de VALIDAÇÃO)
#    Cada partial_fit = 1 época. Para se a perda de validação não melhorar
#    por 'paciencia' épocas e restaura o melhor modelo encontrado.
# ==========================================================
max_epocas = 200
paciencia = 20

hist = {"loss": [], "val_loss": [], "acc": [], "val_acc": []}
melhor_val_loss = np.inf
melhor_modelo = None
sem_melhora = 0

for epoca in range(1, max_epocas + 1):
    modelo.partial_fit(X_train_s, y_train, classes=[0, 1])

    p_tr = modelo.predict_proba(X_train_s)
    p_va = modelo.predict_proba(X_val_s)
    hist["loss"].append(log_loss(y_train, p_tr))
    hist["val_loss"].append(log_loss(y_val, p_va))
    hist["acc"].append(accuracy_score(y_train, p_tr.argmax(axis=1)))
    hist["val_acc"].append(accuracy_score(y_val, p_va.argmax(axis=1)))

    if hist["val_loss"][-1] < melhor_val_loss:
        melhor_val_loss = hist["val_loss"][-1]
        melhor_modelo = copy.deepcopy(modelo)
        sem_melhora = 0
    else:
        sem_melhora += 1

    if epoca % 10 == 0 or epoca == 1:
        print(f"Época {epoca:3d} | loss={hist['loss'][-1]:.4f} | val_loss={hist['val_loss'][-1]:.4f} "
              f"| acc={hist['acc'][-1]:.3f} | val_acc={hist['val_acc'][-1]:.3f}")

    if sem_melhora >= paciencia:
        print(f"\nEarly stopping na época {epoca} (melhor época: {epoca - paciencia})")
        break

modelo = melhor_modelo  # restaura os melhores pesos
print("Épocas treinadas:", len(hist["loss"]))

# Quantidade de parâmetros (pesos + bias)
n_params = sum(w.size for w in modelo.coefs_) + sum(b.size for b in modelo.intercepts_)
print("Total de parâmetros:", n_params)

# Curvas de aprendizado (perda e acurácia: treino x validação)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(hist["loss"], label="Treino")
ax[0].plot(hist["val_loss"], label="Validação")
ax[0].set_title("Perda (Binary Cross-Entropy)")
ax[0].set_xlabel("Época"); ax[0].legend()
ax[1].plot(hist["acc"], label="Treino")
ax[1].plot(hist["val_acc"], label="Validação")
ax[1].set_title("Acurácia")
ax[1].set_xlabel("Época"); ax[1].legend()
plt.tight_layout()
plt.show()

# ==========================================================
# 6) AVALIAÇÃO FINAL NO CONJUNTO DE TESTE (usado só aqui, uma vez)
# ==========================================================
prob_test = modelo.predict_proba(X_test_s)[:, 1]
y_pred = (prob_test >= 0.5).astype(int)

cm = confusion_matrix(y_test, y_pred)
vn, fp, fn, vp = cm.ravel()
print(f"\nMatriz de confusão -> VP={vp} | VN={vn} | FP={fp} | FN={fn}")

print("\nMétricas no teste:")
print(f"Acurácia : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precisão : {precision_score(y_test, y_pred):.4f}")
print(f"Recall   : {recall_score(y_test, y_pred):.4f}")
print(f"F1-Score : {f1_score(y_test, y_pred):.4f}")
print(f"F2-Score : {fbeta_score(y_test, y_pred, beta=2):.4f}")

ConfusionMatrixDisplay(cm, display_labels=["Benigno", "Maligno"]).plot(cmap="Blues")
plt.title("Matriz de confusão - Teste")
plt.show()
# Detecção de Fraude em Cartão de Crédito

Projeto de Machine Learning para detecção de fraudes em transações reais de cartão de crédito, cobrindo todo o pipeline: exploração, preparação, comparação de modelos, ajuste de limiar/hiperparâmetros e explicabilidade com SHAP.

## O Problema e o Desbalanceamento

O dataset possui **99,83% de transações normais (`Class = 0`)** e apenas **0,17% de fraudes (`Class = 1`)**. Em um cenário tão desbalanceado, a **acurácia engana**: um modelo que classifica todas as transações como normais alcança mais de 99,8% de acurácia, mas não detecta nenhuma fraude.

Por isso, a avaliação foca na **classe de fraude (1)** usando:
- **Recall:** proporção de fraudes reais que o modelo conseguiu capturar (prioridade para reduzir prejuízos).
- **Precisão:** proporção de alertas de fraude que eram realmente fraude.
- **F1-Score:** equilíbrio entre precisão e recall.
- **PR-AUC (Curva Precision-Recall):** métrica mais informativa que a curva ROC em bases altamente desbalanceadas.

## Preparação dos Dados

- O dataset é lido diretamente via URL (`pd.read_csv`), sem armazenar o arquivo `.csv` no repositório (respeitando o limite de 100 MB do GitHub):
  `https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`
- Criação da variável `Amount_log` com `np.log1p(Amount)` para reduzir a assimetria dos valores de transação.
- Remoção da coluna `Amount` original após a transformação em log.
- Divisão em treino e teste (`80/20`) com `stratify=y` para preservar a proporção de 0,17% de fraudes nos dois conjuntos (`56.864` transações normais e `98` fraudes no conjunto de teste).
- Padronização com `StandardScaler` encapsulada dentro de `Pipeline` junto aos modelos, evitando vazamento de dados (*data leakage*).

## Comparação de Modelos (limiar 0.5)

| Modelo | Precisão (Fraude) | Recall (Fraude) | F1 (Fraude) | PR-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **XGBoost** | **0.8710** | **0.8265** | **0.8482** | **0.8791** |
| Random Forest | 0.9605 | 0.7449 | 0.8391 | 0.8541 |
| Logistic Regression | 0.0603 | 0.9184 | 0.1131 | 0.7113 |

### Principais observações
- **Logistic Regression:** alcançou o maior recall (`0.9184`), mas com baixíssima precisão (`0.0603`), gerando muitos alarmes falsos (F1 de apenas `0.1131`).
- **Random Forest:** teve a maior precisão (`0.9605`), errando muito pouco quando marca fraude, porém perdeu cerca de 25% das fraudes reais (`recall = 0.7449`).
- **XGBoost:** apresentou o melhor equilíbrio geral, liderando tanto em **F1-Score (`0.8482`)** quanto em **PR-AUC (`0.8791`)**, sendo escolhido para a etapa de ajuste de limiar e hiperparâmetros.

## Limiar de Decisão e Explicabilidade (SHAP)

- **Limiar escolhido:** `0.3` (reduzido de `0.5`), aumentando o **recall** na captura de fraudes às custas de uma pequena queda na precisão (mais falsos positivos para revisão).
- **SHAP (Top variáveis):** o `TreeExplainer` aplicado ao XGBoost mostrou que as variáveis de maior peso foram **`V14`**, **`V4`**, **`V10`**, **`V12`** e **`V8`**, seguidas por `V26`, `V11`, `V7`, `V19` e `Amount_log`:
  - **`V14`, `V10` e `V12`:** valores mais baixos (em azul) tendem a empurrar fortemente a previsão para **fraude** (valores SHAP positivos).
  - **`V4`:** valores mais altos (em vermelho) aumentam a probabilidade de **fraude**, enquanto valores baixos indicam transação normal.
  - **`Amount_log`:** apresentou impacto moderado em comparação às principais componentes PCA.

## O que foi feito além do básico

- Uso de `Pipeline` para todos os modelos desde o treinamento inicial, evitando vazamento de dados.
- Compensação explícita de desbalanceamento no XGBoost via `scale_pos_weight`.
- Busca de hiperparâmetros com `GridSearchCV` otimizando diretamente a métrica `recall`.
- Inclusão da explicação individual de uma fraude real com `shap.plots.waterfall`.

## Como Executar

Abra o arquivo `deteccao_fraude_cartao.ipynb` no Google Colab e execute **Ambiente de execução → Executar tudo**.

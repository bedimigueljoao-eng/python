# Motor Inteligente de Análise e Previsão em Python (`prediction_engine`)

Núcleo estatístico multiestratégia para análise de resultados **Bac Bo** (`P` Jogador, `B` Banca, `T` Empate), desenhado para operação em tempo real via FastAPI e integração com clientes Web e Android.

## Arquitetura Modular

- `data_processor.py`: Validação/normalização de resultados, extração estritamente causal de variáveis (`build_causal_feature_vector`) sem *data leakage*, e persistência transacional SQLite (`rounds`, `predictions`, `audit_revisions`, `adaptive_state`).
- `frequency_analysis.py`:
  - **Estratégia 1 (Frequência Histórica)**: frequências absoluta/relativa, percentuais, encolhimento bayesiano de Dirichlet e comparação com referência teórica Bac Bo (`44.37% / 44.37% / 11.27%`).
  - **Estratégia 2 (Frequência Móvel)**: janelas deslizantes de `5, 10, 20, 30, 50, 100` rondas com cálculo de z-score e deteção de desvio recente.
- `sequence_analysis.py`:
  - **Estratégia 3 (Análise de Sequências)**: sequências consecutivas (*runs*), alternância vs repetição e comparação empírica com contextos históricos semelhantes (sem assumir falácia do apostador).
- `markov_models.py`:
  - **Estratégia 4 (Cadeias de Markov)**: modelos de 1ª, 2ª e 3ª ordem com contagem exata de observações de suporte ($N_{\text{obs}}$) e *backoff* ponderado.
  - **Estratégia 5 (Padrões e Transições)**: matrizes de transição, n-gramas recorrentes e filtragem binomial de padrões sem evidência estatística.
- `statistical_tests.py`:
  - **Estratégia 6 (Análise Estatística)**: Qui-quadrado de aderência e independência, autocorrelação (`lag 1..3`), teste de sequências (Wald-Wolfowitz), deteção de mudança de distribuição, intervalos de confiança de Wilson (95%) e correção **Holm-Bonferroni** para múltiplos testes.
- `machine_learning.py`:
  - **Estratégia 7 (Machine Learning)**: Regressão Logística Multinomial, Random Forest, Gradient Boosting (ou XGBoost se instalado), Classificador Estatístico (GaussianNB) e Ensemble ML, treinados exclusivamente em dados anteriores e acompanhados de validação temporal fora da amostra (OOS).
- `ensemble_engine.py`:
  - **Estratégia 8 (Modelo Adaptativo) + Ensemble**: combinação calibrada (pool linear + log-opinião), atualização gradual de pesos apenas com amostra suficiente, deteção de degradação, cálculo de divergência (Jensen-Shannon) e abstenção explícita (`SEM SUGESTÃO CONFIÁVEL`) quando não há evidência estatística suficiente.
- `probability_calibration.py`: Log Loss, Brier Score, Expected Calibration Error (ECE), intervalos de Wilson e *temperature scaling*.
- `performance_tracker.py`: Contadores permanentes de acertos/erros, janelas móveis (`10/20/50/100`), barra visual de blocos, séries evolutivas e verificação de suficiência amostral.
- `backtesting.py`: Validação sequencial *walk-forward* sem *data leakage*, comparando cada estratégia contra a referência matemática Bac Bo e maioria causal.
- `model_registry.py`: Serialização de modelos treinados via `joblib` e registo de versões.
- `prediction_service.py`: Orquestração automática em 12 passos por cada resultado introduzido e reavaliação auditável em caso de correção histórica.
- `api.py`: Serviço FastAPI pronto para consumo Web e Android (sem segredos embutidos).

## Integração Android (Segurança e Endpoints)

O cliente Android deve comunicar com este serviço por HTTPS (sem armazenar chaves privadas ou credenciais no APK):

- `GET /api/health` — estado do motor Python
- `GET /api/dashboard?bar_limit=20` — estado completo do painel, previsão atual e barra visual
- `POST /api/results` — envia `{ "outcome": "P", "player_dice": 8, "banker_dice": 5 }` e recebe atualização automática em tempo real
- `POST /api/results/bulk` — importação em lote
- `POST /api/results/{position}/correct` — correção auditável
- `POST /api/backtest` — executa simulação *walk-forward*
- `GET /api/predictions` — consulta o registo imutável de previsões e revisões

## Executar Testes Automatizados

```bash
pytest -v tests/test_prediction_engine.py
```

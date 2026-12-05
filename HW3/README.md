# HW3 — Classificação da qualidade de vinhos (TI0175)

Projeto do **Homework III** da disciplina **TI0175 — Inteligência Computacional Aplicada** (DETI/UFC), **Alternativa 2**: dados próprios do grupo (Wine Quality, já analisado no HW1).

O objetivo é comparar um classificador **linear** (regressão logística multinomial) com dois **não lineares** (KNN e SVM com núcleo RBF) e verificar se a estrutura não linear melhora a classificação.

## Dados

- Fonte: [UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) (Cortez et al., 2009). Os arquivos estão em `data/` e são idênticos aos usados no HW1 (SHA-256 registrado em `results/metadados.json`).
- 6497 observações (1599 tintos + 4898 brancos), 11 preditores físico-químicos e nenhum valor ausente.
- Rótulo: `quality` agrupada em 3 classes — **Baixa** (3–5), **Média** (6) e **Alta** (7–9). O tipo de vinho não é usado como preditor.

| Classe | Treino | Teste | Total |
|---|---:|---:|---:|
| Baixa | 1907 | 477 | 2384 |
| Média | 2269 | 567 | 2836 |
| Alta | 1022 | 255 | 1277 |
| **Total** | **5198** | **1299** | **6497** |

## Protocolo

- Há 1179 linhas que repetem os 11 preditores de outra linha. Linhas com preditores idênticos formam um grupo, e cada grupo fica inteiro em uma única partição (`StratifiedGroupKFold`).
- Teste externo com cerca de 20% dos dados (semente 42) e 5 folds de validação no treino (semente 43), compartilhados pelos três modelos.
- Padronização e seleção de atributos ficam dentro do `Pipeline`, ajustadas só no treino de cada fold.
- Os hiperparâmetros são escolhidos pelo F1 macro médio da validação cruzada. O teste é usado uma única vez.
- Grades avaliadas:
  - Logística: número de preditores p ∈ {3, 6, 9, 11} (ranking pela estatística F da ANOVA) × C ∈ {0,01; 0,1; 1; 10; 100}.
  - KNN: K ∈ {3, 5, 9, 15, 25, 41} × votos uniformes ou ponderados pela distância.
  - SVM-RBF: C ∈ {0,1; 1; 10; 100} × γ ∈ {scale; 0,01; 0,1; 1}.
- Comparação estatística:
  - teste exato de McNemar com correção de Holm;
  - intervalo da diferença de acurácia por bootstrap pareado dos 1063 grupos do teste (5000 réplicas, ajuste de Bonferroni).

## Resultados

| Modelo | Configuração | F1 macro CV | Acurácia teste | F1 macro teste |
|---|---|---:|---:|---:|
| Majoritário | sempre "Média" | — | 0,436 | 0,203 |
| Logística | p = 11, C = 1 | 0,551 | 0,560 | 0,532 |
| KNN | K = 25, distância | 0,590 | 0,564 | 0,548 |
| SVM-RBF | C = 10, γ = scale | 0,588 | 0,587 | 0,566 |

A SVM teve o melhor desempenho pontual. Após a correção de Holm, porém, nenhuma diferença entre os modelos é significativa (p ≥ 0,138), e todos os intervalos de bootstrap contêm zero. Os detalhes estão no artigo.

## Estrutura

```text
HW3_Wine_final/
├── data/                      CSVs originais da UCI
├── src/run_hw3.py             pipeline completo (único ponto de execução)
├── results/                   saídas numéricas geradas pelo script
├── artigo/
│   ├── main.tex               artigo IEEE (texto)
│   ├── main.pdf               artigo compilado
│   ├── tab_*.tex              tabelas geradas pelo script
│   └── figuras/               figuras geradas pelo script
├── entregas_individuais/      código original do integrante 3 (KNN/SVM)
├── AI_LOG.md                  registro de uso de IA (prompts e respostas)
├── ai_transcricoes/           transcrições completas das conversas com IA
├── requirements.txt
└── README.md
```

Principais arquivos em `results/`:
- `cv_*.csv`: todas as combinações de cada grade, com as métricas de cada fold.
- `metricas_teste.csv`, `confusao_*.csv` e `relatorio_*.csv`: métricas no teste, matrizes de confusão e métricas por classe.
- `previsoes_teste.csv`: previsão de cada modelo para cada amostra do teste.
- `mcnemar.csv` e `bootstrap_diferencas.csv`: comparações estatísticas.
- `coeficientes_logistica.csv` e `escore_F_treino.csv`: coeficientes padronizados e ranking dos preditores.
- `particoes.csv`: partição e fold de cada linha.
- `metadados.json`: sementes, versões, hashes dos dados e hiperparâmetros.

## Como executar

Python 3.13 (testado com 3.13.18). **Todos os comandos a partir da raiz do projeto.**

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/run_hw3.py                 # cerca de 1 minuto com 2 núcleos
```

O script recria todos os arquivos de `results/`, as tabelas `artigo/tab_*.tex` e as figuras `artigo/figuras/*.pdf`. Para compilar o artigo (pdfLaTeX com IEEEtran e babel em português; no Overleaf, envie a pasta `artigo/`):

```bash
cd artigo
pdflatex main.tex && pdflatex main.tex
```

## Contribuições

- **João Victor Marques Falcão** — leitura dos dados, definição das classes e protocolo de partição agrupada.
- **Lucas Teixeira Holanda** — regressão logística multinomial e seleção do número de preditores.
- **João Victor de Abreu Silva** — KNN e SVM-RBF (código original em `entregas_individuais/integrante3_knn_svm/`; o pipeline final reproduz exatamente suas previsões).
- **Lucas Martins Menezes** — comparação estatística, integração do código e redação final do artigo.

Todos revisaram o artigo e os resultados.

## Uso de inteligência artificial

Usamos ChatGPT (OpenAI) e Claude (Anthropic) no desenvolvimento do código, na consolidação dos resultados e na redação do artigo. Os prompts e as respostas estão registrados em [`AI_LOG.md`](AI_LOG.md), e as transcrições completas das conversas, em [`ai_transcricoes/`](ai_transcricoes/).

## Referência dos dados

P. Cortez, A. Cerdeira, F. Almeida, T. Matos e J. Reis, “Modeling wine preferences by data mining from physicochemical properties”, *Decision Support Systems*, vol. 47, no. 4, pp. 547–553, 2009.

# Predictive Maintenance AI
### Sistema de Inteligência Artificial para Análise Preditiva de Falhas Industriais

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange)
![Status](https://img.shields.io/badge/Status-Em%20Desenvolvimento-yellow)

## 1. Sobre o Projeto

O **Predictive Maintenance AI** é um projeto de Ciência de Dados e Inteligência Artificial desenvolvido com Python, cujo objetivo é analisar dados históricos de sensores industriais e construir modelos de Machine Learning capazes de identificar padrões associados à ocorrência de falhas em equipamentos.

A solução utiliza técnicas de análise exploratória, preparação de dados, engenharia de atributos, balanceamento de classes e treinamento de algoritmos de classificação.

O projeto faz parte da atividade avaliativa **Desenvolvimento de IA para Análise Preditiva [T6] – Módulo 1 – Semana 14**.

## 2. Problema

No ambiente industrial, falhas inesperadas em máquinas podem provocar:

- Interrupções na linha de produção.
- Aumento dos custos de manutenção.
- Perdas financeiras.
- Redução da produtividade.
- Danos aos equipamentos.

A proposta é utilizar dados coletados por sensores para desenvolver modelos capazes de classificar o funcionamento dos equipamentos.

A variável alvo utilizada é:

| Valor | Significado |
|---|---|
| 0 | Máquina funcionando normalmente |
| 1 | Falha identificada |

## 3. Objetivo

Desenvolver um pipeline completo de Machine Learning para análise preditiva de falhas industriais, aplicando técnicas de preparação de dados e comparando dois algoritmos de classificação:

- K-Nearest Neighbors (KNN).
- Decision Tree (Árvore de Decisão).

O desempenho dos modelos será avaliado por meio da acurácia no conjunto de teste, considerando também o desbalanceamento da variável alvo.

## 4. Tecnologias e Bibliotecas

| Tecnologia | Aplicação |
|---|---|
| Python | Linguagem de programação |
| Pandas | Manipulação e análise de dados |
| NumPy | Operações matemáticas |
| Matplotlib | Visualização gráfica |
| Seaborn | Análise estatística e gráficos |
| Scikit-learn | Treinamento e avaliação dos modelos |
| Imbalanced-learn | Balanceamento de classes com SMOTE |
| Jupyter Notebook | Desenvolvimento e documentação |
| Git | Controle de versão |
| GitHub | Hospedagem e compartilhamento do projeto |

## 5. Estrutura do Projeto

```text
predictive-maintenance-ai/
│
├── data/
│   └── manutencao_preditiva.csv
│
├── notebooks/
│   └── analise_preditiva.ipynb
│
├── README.md
│
├── requirements.txt
│
└── .gitignore
```

### Descrição dos diretórios

- **data/**: armazena a base de dados utilizada no projeto.
- **notebooks/**: contém o notebook principal com todas as etapas do desenvolvimento.
- **README.md**: documentação geral da aplicação.
- **requirements.txt**: lista das bibliotecas e dependências necessárias.
- **.gitignore**: define os arquivos e diretórios que não devem ser versionados.

## 6. Etapas do Desenvolvimento

O projeto está organizado em sete fases principais.

### Fase 1 – Análise Exploratória de Dados (EDA)

Objetivo: conhecer a estrutura e o comportamento da base de dados.

Atividades:

- Identificação da quantidade de linhas e colunas.
- Verificação dos tipos de dados.
- Análise estatística com `describe()`.
- Construção de histogramas.
- Análise da distribuição da variável alvo.
- Construção de mapa de calor de correlação de Pearson.
- Interpretação dos padrões identificados.

### Fase 2 – Limpeza e Tratamento de Dados

Objetivo: garantir a qualidade dos dados utilizados no treinamento.

Atividades:

- Identificação e remoção de registros duplicados, quando existentes.
- Identificação de valores ausentes.
- Imputação utilizando média ou mediana, conforme a distribuição.
- Identificação e interpretação de outliers por meio de boxplots.

### Fase 3 – Feature Engineering

Objetivo: criar novos atributos a partir das variáveis existentes.

Será criada a variável:

**Potência (indicador calculado)**

```python
df["potencia"] = (
    df["velocidade_rotacao_rpm"] *
    df["torque_nm"]
)
```

Essa operação combina velocidade de rotação e torque, criando um novo atributo para utilização na modelagem.

### Fase 4 – Divisão e Balanceamento dos Dados

Objetivo: preparar os dados para treinamento e avaliação.

Atividades:

- Separação das variáveis preditoras (X) e variável alvo (y).
- Exclusão de colunas identificadoras.
- Exclusão das colunas de causa da falha para evitar Data Leakage.
- Codificação da variável categórica `tipo`.
- Divisão em 80% para treinamento e 20% para teste.
- Utilização de `stratify=y`.
- Aplicação de SMOTE ou Random Under Sampling exclusivamente no conjunto de treinamento.

### Fase 5 – Escalonamento de Variáveis

Objetivo: padronizar as variáveis contínuas utilizadas pelo KNN.

Será utilizado o `StandardScaler`.

Procedimentos:

- Aplicação de `fit_transform()` nos dados de treinamento.
- Aplicação de `transform()` nos dados de teste.
- Manutenção dos dados da Árvore de Decisão sem escalonamento.

### Fase 6 – Ajuste de Parâmetros e Combate ao Overfitting

Objetivo: comparar diferentes configurações dos algoritmos.

**KNN**

Serão avaliados os valores:

- K = 3
- K = 5
- K = 7

**Árvore de Decisão**

Serão avaliadas as configurações:

- max_depth = 3
- max_depth = 5
- max_depth = None

Será registrada a acurácia no treinamento e no teste para identificar possíveis situações de overfitting.

### Fase 7 – Avaliação e Veredito Final

Objetivo: comparar os modelos e selecionar aquele que apresentar melhor desempenho.

Serão avaliados:

- Acurácia do melhor KNN no teste.
- Acurácia da melhor Árvore de Decisão no teste.
- Diferença entre as acurácias de treinamento e teste.
- Comparação com a proporção da classe majoritária no conjunto de teste.
- Identificação do modelo mais adequado.

Como análise complementar, poderão ser utilizadas a matriz de confusão e a métrica Recall da classe Falha = 1.

## 7. Instalação e Configuração

### Pré-requisitos

- Python 3 instalado.
- Visual Studio Code.
- Extensão Python para VS Code.
- Extensão Jupyter para VS Code.
- Git instalado.

### 7.1 Clonar o repositório

```bash
git clone URL_DO_REPOSITORIO
```

Substitua `URL_DO_REPOSITORIO` pelo endereço real do repositório GitHub.

### 7.2 Acessar a pasta do projeto

```bash
cd predictive-maintenance-ai
```

### 7.3 Criar ambiente virtual

Windows:

```bash
python -m venv .venv
```

### 7.4 Ativar o ambiente virtual

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 7.5 Instalar as dependências

```bash
pip install -r requirements.txt
```

### 7.6 Executar o projeto

Abra o Visual Studio Code, acesse a pasta do projeto e abra o notebook:

```text
notebooks/analise_preditiva.ipynb
```

Selecione o ambiente Python `.venv` como kernel e execute as células na ordem apresentada.

## 8. Base de Dados

O projeto utiliza uma base de dados histórica de manutenção preditiva industrial em formato CSV.

Principais variáveis:

| Variável | Descrição |
|---|---|
| udi | Identificador único do registro |
| id_produto | Identificação do produto |
| tipo | Categoria do produto |
| temperatura_ar_k | Temperatura do ar |
| temperatura_processo_k | Temperatura do processo |
| velocidade_rotacao_rpm | Velocidade de rotação |
| torque_nm | Torque |
| desgaste_ferramenta_min | Desgaste da ferramenta |
| falha_maquina | Variável alvo |
| falha_twf | Indicador de causa de falha |
| falha_hdf | Indicador de causa de falha |
| falha_pwf | Indicador de causa de falha |
| falha_osf | Indicador de causa de falha |
| falha_rnf | Indicador de causa de falha |

A base deve ser disponibilizada na pasta `data/`, respeitando o caminho relativo utilizado no notebook.

## 9. Resultados Obtidos

Esta seção será preenchida após a execução completa do pipeline.

| Modelo | Parâmetros | Acurácia no treino | Acurácia no teste |
|---|---|---|---|
| KNN | K = melhor configuração | A preencher | A preencher |
| Árvore de Decisão | max_depth = melhor configuração | A preencher | A preencher |

### Conclusão

Após o treinamento e a avaliação, será realizada uma comparação entre os modelos, considerando a capacidade de generalização e a proporção da classe majoritária.

O modelo selecionado deverá apresentar resultados fundamentados nos dados de teste, e não somente no desempenho de treinamento.

## 10. Possíveis Melhorias Futuras

Como continuidade do projeto, poderão ser implementadas:

- Avaliação de novos algoritmos de classificação.
- Otimização de hiperparâmetros.
- Avaliação com precisão, recall e F1-score.
- Validação cruzada.
- Desenvolvimento de uma interface para previsão.
- Implementação de uma API para disponibilizar as previsões.
- Monitoramento do desempenho do modelo em produção.

## 11. Versionamento

O desenvolvimento utiliza Git e GitHub, seguindo uma organização com branches:

- `main`: versão final e estável.
- `develop`: integração das funcionalidades.
- `feature/*`: desenvolvimento individual das funcionalidades.

Os commits deverão apresentar mensagens objetivas, identificando as alterações realizadas.

## 12. Autor

**Alexandre Correa de Oliveira**

Projeto acadêmico desenvolvido como parte da formação em Desenvolvimento de IA para Análise Preditiva – Turma T6.

## 13. Licença e Finalidade

Projeto desenvolvido para fins educacionais e de aprendizado em Ciência de Dados, Python e Inteligência Artificial.

---

**Predictive Maintenance AI – Inteligência Artificial aplicada à Manutenção Preditiva.**
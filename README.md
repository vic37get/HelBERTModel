# HelBERT

Modelo de linguagem baseado em BERT, pré-treinado em textos de editais de licitação e documentos do domínio jurídico-administrativo brasileiro.

O HelBERT foi desenvolvido como trabalho de conclusão de curso em Ciência da Computação na UFPI. A proposta é simples: modelos de linguagem genéricos conhecem mal o vocabulário e as estruturas de editais públicos, e um modelo pré-treinado nesse domínio tende a se sair melhor em tarefas como classificação de documentos e reconhecimento de entidades nomeadas.

O modelo está publicado no Hugging Face: [vic35get/HelBERT-base](https://huggingface.co/vic35get/HelBERT-base).

## O que há neste repositório

- Pré-treinamento do modelo com Masked Language Modeling a partir de corpora de editais.
- Fine-tuning para tarefas específicas, incluindo classificação de textos e reconhecimento de entidades nomeadas.
- Avaliação e cálculo de métricas dos modelos treinados.
- Scripts de limpeza, preparação de dados e visualização de resultados.
- Experimentos com destilação de modelos e modelagem de sequências longas.

## Estrutura

O código principal fica em `Codigos/`, organizado por etapa do pipeline:

- `BaseDeDados/`: limpeza, preparação e manipulação de datasets.
- `PreTreinamento/`: scripts de pré-treinamento do HelBERT.
- `FineTuning/`: fine-tuning e avaliação por tarefa, como classificação e entidades nomeadas.
- `CalculoMetricasHelBERTs/`: cálculo e análise de métricas.
- `Distilled/`: técnicas de destilação de modelos.
- `LSG/`: métodos para modelagem de sequências longas.
- `Graficos/`: geração de gráficos e visualizações.
- `utils/`: funções utilitárias.

## Como usar o modelo

```python
from transformers import AutoTokenizer, AutoModelForMaskedLM

tokenizer = AutoTokenizer.from_pretrained("vic35get/HelBERT-base")
model = AutoModelForMaskedLM.from_pretrained("vic35get/HelBERT-base")
```

## Como executar o pipeline

1. Instale as dependências com `pip install -r requirements.txt`.
2. Prepare os dados com os scripts em `Codigos/BaseDeDados/`.
3. Execute o pré-treinamento com os scripts em `Codigos/PreTreinamento/`.
4. Faça o fine-tuning para a tarefa desejada com os scripts em `Codigos/FineTuning/`.

## Autor

Victor Ribeiro da Silva. Contato pelo [LinkedIn](https://www.linkedin.com/in/victor-ribeiro-silvaa) e pelo [Hugging Face](https://huggingface.co/vic35get).

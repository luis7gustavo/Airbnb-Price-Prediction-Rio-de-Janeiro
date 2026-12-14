# Airbnb Rio | Estimativa da diária anunciada

Projeto de regressão geoespacial para estimar o preço anunciado de imóveis inteiros e quartos privados no Rio de Janeiro. **Não estima preço efetivamente pago, ocupação, receita nem preço ótimo.**

## Resultados reproduzidos

Snapshot do Inside Airbnb, coletado de 26 a 28/09/2025. Dos 43.068 registros brutos, 30.123 passaram pela seleção de colunas, remoção de faltantes e pelo recorte fixo de preço (acima de R$ 30 e abaixo de R$ 3.000). A mediana nesse subconjunto é R$ 292. Usamos os dois tipos abaixo na avaliação:

| Tipo | Anúncios de teste | MAE, mediana por bairro | MAE, XGBoost | RMSE, XGBoost |
| --- | ---: | ---: | ---: | ---: |
| Casa ou apartamento inteiro | 5.172 | R$ 216,39 | R$ 140,45 | R$ 262,68 |
| Quarto privado | 926 | R$ 140,36 | R$ 110,85 | R$ 211,44 |

Os dois modelos foram avaliados nos mesmos anúncios de teste de cada tipo. O relatório [evaluation.json](reports/evaluation.json) inclui RMSE da referência, contagem de anfitriões, versões e hash do arquivo. O ganho de MAE vale para este snapshot e este protocolo, não para safras futuras.

## Metodologia

- O [dicionário do Inside Airbnb](https://github.com/inside-airbnb/research-start-here/blob/main/docs/data-dictionary.md) especifica preço na moeda local. No Rio, o símbolo de dólar é um artefato do CSV. O pipeline remove o símbolo e o separador de milhares, sem fazer conversão cambial. Métricas e gráficos de versões antigas com conversão não são comparáveis ao novo benchmark.
- Distâncias a praias e pontos de referência são determinísticas. A codificação de bairro é ajustada só no treino. O agrupamento espacial anterior, ajustado antes da divisão, não é usado.
- Em cada tipo de acomodação, separamos cerca de 20% dos anfitriões para teste usando semente fixa. O mesmo anfitrião não aparece nos dois conjuntos do modelo. A referência é a mediana de treino por bairro, com a mediana do tipo quando o bairro não aparece no treino.
- XGBoost usa hiperparâmetros fixos e ajusta o logaritmo do preço; as métricas usam a escala original em reais. O holdout separa anfitriões, não datas ou bairros. A amostra exclui anúncios com campos ausentes e extremos fora da faixa, e os resultados não representam todo o mercado.

## Executar

Com Python 3.11 ou superior (benchmark reproduzido em 3.12):

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python main.py
```

Por padrão usa o snapshot do Rio incluído no repositório e grava `reports/evaluation.json`. Use `--plots` para abrir gráficos exploratórios e de diagnóstico. `--data` aceita outro snapshot **do Rio** em formato `listings.csv.gz` e `--metrics` permite salvar o relatório em outro caminho. O modo padrão não consulta serviços externos. Dados: [Inside Airbnb](https://insideairbnb.com/get-the-data/).
